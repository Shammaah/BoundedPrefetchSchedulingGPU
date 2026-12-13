"""Shared code: model loading, VRAM budget, offload modes, metrics, and the bounded prefetch executor."""
import hashlib, json, os, resource, socket, subprocess, threading, time
from collections import defaultdict

import psutil
import torch

from ring import ALIGN, Ring, align

GB = 1024 ** 3
MB = 1024 ** 2
# one precision for every run (project rule), from config.sh: bf16 on Ampere (RTX 30xx / A-series) and newer, else fp16
DTYPE = {"bf16": torch.bfloat16, "fp16": torch.float16}[os.environ.get("P23_DTYPE", "bf16")]
DEV = torch.device("cuda")

MODELS = {
    # ~7 GB of 16-bit weights: fits whole on a 12+ GB GPU, must offload on smaller ones
    "sdxl": dict(repo="stabilityai/stable-diffusion-xl-base-1.0", steps=30, guidance=5.0, call={}, variant="fp16",
                 res=sorted(int(x) for x in os.environ.get("SDXL_RES", "512 768 1024").split())),
}


# ---------------------------------------------------------------- setup helpers
def set_vram_budget(budget_gb):
    """Cap the PyTorch caching allocator at budget_gb (0 = no cap). Same precision for all budgets."""
    total = torch.cuda.get_device_properties(0).total_memory
    if budget_gb and budget_gb * GB < total:
        torch.cuda.set_per_process_memory_fraction(budget_gb * GB / total, 0)
    return total / GB


def load_pipe(model):
    from diffusers import DiffusionPipeline
    kw = {"variant": MODELS[model]["variant"]} if MODELS[model].get("variant") else {}
    pipe = DiffusionPipeline.from_pretrained(MODELS[model]["repo"], torch_dtype=DTYPE, **kw)
    pipe.set_progress_bar_config(disable=True)
    if os.environ.get("P23_VAE_TILING", "0") == "1":   # small GPUs: tiled VAE decode, identical for every mode
        pipe.vae.enable_tiling()
    return pipe


def denoiser(pipe):
    return pipe.transformer if getattr(pipe, "transformer", None) is not None else pipe.unet


def text_encoders(pipe):
    return [m for m in (getattr(pipe, "text_encoder", None), getattr(pipe, "text_encoder_2", None)) if m is not None]


def nbytes(module):
    return sum(t.numel() * t.element_size() for t in list(module.parameters()) + list(module.buffers()))


def split_groups(module, max_bytes, prefix="", out=None):
    """Split a model into offload groups of at most ~max_bytes, following the module tree.
    A ModuleList / ModuleDict is never a group: it is never called, so its hooks would never load its weights
    (in SDXL e.g. down_blocks.2.resnets, mid_block.resnets). Its children are grouped instead."""
    out = [] if out is None else out
    kids = list(module.named_children())
    size = nbytes(module)
    container = isinstance(module, (torch.nn.ModuleList, torch.nn.ModuleDict))
    if (size <= max_bytes and not container) or not kids:
        if size > 0:
            out.append((prefix or "root", module))
        return out
    for n, c in kids:
        split_groups(c, max_bytes, f"{prefix}.{n}" if prefix else n, out)
    return out


def force_cuda_execution_device(pipe):
    """Our executor keeps weights on CPU between uses, so tell the pipeline to create latents etc. on CUDA."""
    cls = pipe.__class__
    pipe.__class__ = type(cls.__name__ + "OnCuda", (cls,), {"_execution_device": property(lambda s: DEV)})


def inputs_to_cuda(module):
    """Move a module's tensor inputs to CUDA before its forward. Diffusers >= 0.43 puts the token ids on the device of
    the text encoder's weights, which our executor keeps on CPU between uses, so the ids would stay on CPU."""
    mv = lambda x: x.to(DEV) if torch.is_tensor(x) else x
    module.register_forward_pre_hook(
        lambda m, args, kwargs: (tuple(mv(a) for a in args), {k: mv(v) for k, v in kwargs.items()}),
        with_kwargs=True)


def host_stats():
    out = {"rss_gb": psutil.Process().memory_info().rss / GB,
           "maxrss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2}
    try:  # newer PyTorch only. Tensor.pin_memory() and Diffusers' pinned copies go through this allocator.
        hs = torch.cuda.host_memory_stats()
        for k, name in (("allocated_bytes.current", "pinned_alloc_gb"), ("allocated_bytes.peak", "pinned_alloc_peak_gb"),
                        ("reserved_bytes.current", "pinned_reserved_gb"), ("reserved_bytes.peak", "pinned_reserved_peak_gb")):
            if k in hs:
                out[name] = hs[k] / GB
    except Exception:
        pass
    return out


class H2DCounter:
    """Counts host->GPU bytes for ANY offload mode (ours, Diffusers group offload, Accelerate sequential/model
    offload), by wrapping Tensor.to / Tensor.cuda / Tensor.copy_ while active. The wrapper adds Python overhead
    to every .to call, so it is used in a separate counting pass, never while latency is measured.
    Counts every CPU->CUDA copy (weights, latents, embeddings); copies issued from C++ are not seen."""

    def __init__(self):
        self.bytes, self.copies, self.pinned_bytes = 0, 0, 0
        self._orig = {}

    def _add(self, src, n):
        self.bytes += n; self.copies += 1
        if src.is_pinned():
            self.pinned_bytes += n

    def __enter__(self):
        T, c = torch.Tensor, self
        self._orig = dict(to=T.to, cuda=T.cuda, copy_=T.copy_)
        o = self._orig

        def to(t, *args, **kw):
            out = o["to"](t, *args, **kw)
            if t.device.type == "cpu" and isinstance(out, torch.Tensor) and out.device.type == "cuda":
                c._add(t, out.numel() * out.element_size())
            return out

        def cuda(t, *args, **kw):
            out = o["cuda"](t, *args, **kw)
            if t.device.type == "cpu":
                c._add(t, out.numel() * out.element_size())
            return out

        def copy_(t, src, *args, **kw):
            if t.device.type == "cuda" and isinstance(src, torch.Tensor) and src.device.type == "cpu":
                c._add(src, src.numel() * src.element_size())
            return o["copy_"](t, src, *args, **kw)

        T.to, T.cuda, T.copy_ = to, cuda, copy_
        return self

    def __exit__(self, *exc):
        for k, f in self._orig.items():
            setattr(torch.Tensor, k, f)
        return False


def env_info():
    """Reproducibility fields recorded in every result: versions, driver, CUDA, PCIe link, host."""
    out = dict(host=socket.gethostname(), torch=torch.__version__, cuda=torch.version.cuda,
               gpu=torch.cuda.get_device_name(0))
    try:
        import diffusers, transformers, accelerate
        out.update(diffusers=diffusers.__version__, transformers=transformers.__version__,
                   accelerate=accelerate.__version__)
    except Exception:
        pass
    q = "driver_version,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max"
    try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader", "-i",
                            os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]],
                           capture_output=True, text=True, timeout=20).stdout.strip().split("\n")[0]
        for k, v in zip(q.split(","), [x.strip() for x in r.split(",")]):
            out[k.replace(".", "_")] = v
    except Exception:
        pass
    return out


def file_sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def gpu_stats():
    return {"peak_alloc_gb": torch.cuda.max_memory_allocated() / GB,
            "peak_reserved_gb": torch.cuda.max_memory_reserved() / GB}


class NvmlPeak:
    """Peak device memory as NVML sees it, sampled in a background thread. Unlike PyTorch's allocator peaks it
    includes the CUDA context, cuBLAS/cuDNN workspaces and other processes (e.g. the desktop). Start it before
    CUDA is initialised: the first sample is then the memory other processes already hold."""

    def __init__(self, every_s=0.02):
        self.every_s, self.start, self.peak, self.total, self._t = every_s, None, None, None, None

    def __enter__(self):
        try:
            import pynvml
            pynvml.nvmlInit()
            h = pynvml.nvmlDeviceGetHandleByIndex(int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] or 0))
            used = lambda: pynvml.nvmlDeviceGetMemoryInfo(h).used
            m = pynvml.nvmlDeviceGetMemoryInfo(h)
            self.total, self.start, self.peak = m.total, m.used, m.used
        except Exception:   # no NVML (or a UUID in CUDA_VISIBLE_DEVICES): record nothing
            return self
        self._stop = threading.Event()

        def poll():
            while not self._stop.is_set():
                self.peak = max(self.peak, used())
                self._stop.wait(self.every_s)
        self._t = threading.Thread(target=poll, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        if self._t is not None:
            self._stop.set(); self._t.join()
        return False

    def stats(self):
        if self.peak is None:
            return {}
        return {"nvml_total_gb": self.total / GB, "nvml_other_gb": self.start / GB,      # held before this run
                "nvml_peak_used_gb": self.peak / GB, "nvml_peak_ours_gb": (self.peak - self.start) / GB}


_CYCLES_PER_MS = None


def gpu_cycles_per_ms():
    """Calibrate torch.cuda._sleep (busy-wait in GPU clock cycles) once per process."""
    global _CYCLES_PER_MS
    if _CYCLES_PER_MS is None:
        n = 50_000_000
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda._sleep(n // 10)                      # warm-up
        s.record(); torch.cuda._sleep(n); e.record(); torch.cuda.synchronize()
        _CYCLES_PER_MS = n / s.elapsed_time(e)
    return _CYCLES_PER_MS


class SlowLink:
    """Emulates a PCIe link `scale` times as fast as the measured one (scale < 1), for the PCIe sensitivity
    experiment: after each group copy, the copy stream busy-waits bytes / bw * (1/scale - 1) ms before the
    group's ready event, so the copy stream (and everything waiting on it) sees the slower bandwidth.
    Compute streams are not touched. Only our executor's copies are slowed (Diffusers baselines are not)."""

    def __init__(self, scale, bw_GBps):
        self.scale, self.bw = scale, bw_GBps
        self.cyc = gpu_cycles_per_ms()

    def delay(self, nbytes):
        extra_ms = nbytes / (self.bw * GB) * 1e3 * (1 / self.scale - 1)
        if extra_ms > 0:
            torch.cuda._sleep(int(extra_ms * self.cyc))


# ---------------------------------------------------------------- bounded prefetch executor
def _layout(tensors):
    """Byte offsets of tensors packed into one buffer (each aligned to ALIGN), and the total size."""
    offs, n = [], 0
    for t in tensors:
        offs.append(n)
        n += align(t.numel() * t.element_size())
    return offs, n


def _view(buf, start, like):
    """A tensor shaped like `like`, backed by buf[start : start + nbytes] (buf is uint8)."""
    n = like.numel() * like.element_size()
    return buf[start:start + n].view(like.dtype).view(like.shape)


def _host_register(base):
    """Page-lock an existing CPU buffer in place (exact size, unlike the power-of-two rounding of
    Tensor.pin_memory()'s caching allocator). Returns True if the buffer is now pinned."""
    try:
        torch.cuda.cudart().cudaHostRegister(base.data_ptr(), base.numel() * base.element_size(), 0)
        return base.is_pinned()
    except Exception:
        return False


def _host_unregister(base):
    try:
        torch.cuda.cudart().cudaHostUnregister(base.data_ptr())
    except Exception:
        pass


class PrefetchExecutor:
    """Streams groups of a module CPU(pinned) -> GPU on a side CUDA stream.

    Memory (plan step 18):
    * GPU: streamed groups live in ONE preallocated ring buffer of `window_bytes` (ring.py), allocated at the
      first load of a phase and freed by release(). A finished group's space is released with an event recorded
      on the compute stream; the copy stream waits on that event before overwriting it. No record_stream, so
      memory release is predictable and streamed weights never take more than the ring. If a load cannot fit
      (should not happen) it falls back to an ordinary allocation, counted in stats["ring_overflow"].
    * Host: each streamed group's weights are packed into one CPU buffer page-locked in place with
      cudaHostRegister: a fixed pinned pool of exactly the streamed bytes (stats["pinned_bytes"]), charged to the
      host budget. Kept on the module, so a rebuilt executor reuses it instead of pinning twice.

    Scheduling:
    * resident groups (and any params not in a group) live on the GPU,
    * streamed groups are copied in just before use and dropped right after,
    * prefetching walks ahead in the traced call order (wrapping into the next denoising step)
      while the streamed groups fit in the ring (window_bytes, the VRAM budget for streaming),
    * max_depth optionally caps the number of groups in flight (used for fixed-depth ablations),
    * lookahead {group: d} (from the planner) caps it per position: while group c runs, at most the next d
      streamed groups are in flight. Missing groups / None = fill the window,
    * timing=True measures per-group GPU time and workspace synchronously (inventory runs only),
    * measure=True records CUDA events (no synchronisation) for per-group compute and transfer time; the
      runtime adapter (adaptive.py) reads them through harvest() and sets on_forward to run at each step.
    """

    def __init__(self, module, groups, window_bytes, resident=(), min_group_bytes=4 * MB,
                 pin=True, max_depth=None, timing=False, assume_order=False, lookahead=None, order=None,
                 slow_link=None):
        self.window, self.max_depth, self.timing, self.pin = window_bytes, max_depth, timing, pin
        self.slow_link = slow_link
        self.buf, self.ring, self.loads = None, None, 0
        self.lookahead = lookahead
        self.measure, self.on_forward, self.samples = False, None, []   # samples: (kind, name, start, end)
        self.copy_stream = torch.cuda.Stream()
        self.groups, self.handles = {}, []
        self.order, self.traced, self.calls, self.cursor = [], False, 0, -1
        self.gpu_bytes = 0
        self.stats = defaultdict(float)
        self.times = defaultdict(list)       # group -> [ms]
        self.work = defaultdict(float)       # group -> peak workspace bytes
        streamed_ids = set()
        for name, m in groups:
            b = nbytes(m)
            if name in resident or b < min_group_bytes:
                continue
            ts = list(m.parameters()) + list(m.buffers())
            cpu = self._pin_group(m, ts) if pin else [t.data.cpu() for t in ts]
            for t, c in zip(ts, cpu):
                t.data = c
                streamed_ids.add(id(t))
            offs, lay = _layout(cpu)
            contiguous = all(c.is_contiguous() for c in cpu)
            self.groups[name] = dict(name=name, tensors=ts, cpu=cpu, bytes=b, event=None, on_gpu=False,
                                     offs=offs, layout=lay, ringable=contiguous, key=None)
            self.handles.append(m.register_forward_pre_hook(self._pre_hook(name)))
            self.handles.append(m.register_forward_hook(self._post_hook(name)))
        for name, m in groups:   # resident groups: timing-only hooks so the adapter also sees their compute time
            if name in resident and nbytes(m) >= min_group_bytes:
                self.handles.append(m.register_forward_pre_hook(self._res_pre(name)))
                self.handles.append(m.register_forward_hook(self._res_post(name)))
        # everything else (resident groups + glue params) goes to the GPU
        for t in list(module.parameters()) + list(module.buffers()):
            if id(t) not in streamed_ids:
                t.data = t.data.to(DEV)
                self.stats["resident_bytes"] += t.numel() * t.element_size()
        for name, m in groups:   # a group that became resident on a rebuild: return its pinned pool
            if name not in self.groups and getattr(m, "_p23_pool", None) is not None:
                torch.cuda.synchronize()
                _host_unregister(m._p23_pool)
                m._p23_pool = None
        self._lays = [g["layout"] for g in self.groups.values()]
        self.handles.append(module.register_forward_pre_hook(self._top_pre))
        if assume_order:  # run-once modules (text encoders): registration order ~ execution order
            self.order, self.traced = list(self.groups), True
        elif order is not None:  # call order known from the inventory (rebuilds): skip the slow tracing forward
            known = [n for n in order if n in self.groups]
            if set(known) == set(self.groups):
                self.order, self.traced = known, True

    def _pin_group(self, m, ts):
        """Pinned CPU copies of a group's tensors, packed in one page-locked buffer (the pinned pool)."""
        cpu = [t.data.cpu() for t in ts]
        if all(c.is_pinned() for c in cpu):          # rebuilt executor: the pool is already there
            pool = getattr(m, "_p23_pool", None)
            self.stats["pinned_bytes"] += pool.numel() if pool is not None else sum(
                c.numel() * c.element_size() for c in cpu)
            return cpu
        offs, total = _layout(cpu)
        base = torch.empty(max(total, 1), dtype=torch.uint8)
        if _host_register(base):
            views = []
            for c, o in zip(cpu, offs):
                v = _view(base, o, c)
                v.copy_(c)
                views.append(v)
            m._p23_pool = base
            self.stats["pinned_bytes"] += base.numel()
            return views
        self.stats["pin_fallback"] += 1               # cudaHostRegister unavailable: per-tensor pin_memory()
        out = [c.pin_memory() for c in cpu]
        self.stats["pinned_bytes"] += sum(c.numel() * c.element_size() for c in out)
        return out

    # -- GPU ring
    @property
    def ring_size(self):
        """The window, but no more than the streamed groups (or max_depth of them) can use. Follows changes of
        self.window (adaptive re-plans between calls, after release() has freed the ring).
        Window 0 (inventory runs): no ring, no prefetch, loads use ordinary allocations."""
        lays = self._lays
        if self.window <= 0 or not lays:
            return 0
        cap = sum(lays) if not self.max_depth else min(sum(lays), (self.max_depth + 2) * max(lays))
        return max(min(int(self.window), cap), max(lays))

    def _ensure_ring(self):
        if self.ring is None and self.ring_size > 0:
            self.buf = torch.empty(self.ring_size, dtype=torch.uint8, device=DEV)
            self.ring = Ring(self.ring_size)
            self.stats["ring_gb"] = self.ring_size / GB

    def _fits(self, g):
        if self.ring_size > 0 and g["ringable"]:
            self._ensure_ring()
            return self.ring.fits(g["layout"])
        return self.gpu_bytes + g["bytes"] <= self.window

    # -- tracing: the first full forward records the call order, later forwards reuse it
    def _top_pre(self, module, args):
        self.calls += 1
        if self.calls == 2:
            self.traced = True
        self.cursor = -1 if not self.traced else self.cursor
        if self.traced and self.on_forward is not None:
            self.on_forward(self)

    # -- runtime measurement (CUDA events; read later without blocking)
    def _mark(self, stream):
        e = torch.cuda.Event(enable_timing=True)
        e.record(stream)
        return e

    def _res_pre(self, name):
        def hook(module, args):
            if self.measure:
                self._res_t0 = (name, self._mark(torch.cuda.current_stream()))
        return hook

    def _res_post(self, name):
        def hook(module, args, out):
            if self.measure and getattr(self, "_res_t0", (None,))[0] == name:
                self.samples.append(("exec", name, self._res_t0[1], self._mark(torch.cuda.current_stream())))
        return hook

    def harvest(self):
        """Return [(kind, name, ms)] for finished samples; keep the unfinished ones for later."""
        done, keep = [], []
        for kind, name, s, e in self.samples:
            if e.query():
                done.append((kind, name, s.elapsed_time(e)))
            else:
                keep.append((kind, name, s, e))
        self.samples = keep
        return done

    def _onload(self, g):
        got = None
        if self.ring_size > 0 and g["ringable"]:
            self._ensure_ring()
            self.loads += 1
            got = self.ring.alloc(g["layout"], self.loads)
            if got is None:
                self.stats["ring_overflow"] += 1
        with torch.cuda.stream(self.copy_stream):
            if got is not None:
                start, waits = got
                for ev in waits:                      # compute is done with the space we overwrite
                    self.copy_stream.wait_event(ev)
            s = self._mark(self.copy_stream) if self.measure and self.traced else None
            if got is not None:
                for t, c, o in zip(g["tensors"], g["cpu"], g["offs"]):
                    dst = _view(self.buf, start + o, c)
                    dst.copy_(c, non_blocking=self.pin)
                    t.data = dst
                g["key"] = self.loads
            else:
                for t, c in zip(g["tensors"], g["cpu"]):
                    t.data = c.to(DEV, non_blocking=self.pin)
                g["key"] = None
            if self.slow_link is not None:
                self.slow_link.delay(g["bytes"])
            g["event"] = torch.cuda.Event(enable_timing=s is not None)
            g["event"].record(self.copy_stream)
            if s is not None:
                self.samples.append(("xfer", g["name"], s, g["event"]))
        g["on_gpu"] = True
        self.gpu_bytes += g["bytes"]
        self.stats["h2d_bytes"] += g["bytes"]

    def _prefetch(self):
        if not self.traced or not self.order:
            return
        n, depth = len(self.order), 0
        limit = n - 1
        if self.lookahead is not None and self.cursor >= 0:
            limit = min(limit, self.lookahead.get(self.order[self.cursor], limit))
        for k in range(1, limit + 1):
            g = self.groups[self.order[(self.cursor + k) % n]]
            if g["on_gpu"]:
                depth += 1
                continue
            if (self.max_depth and depth >= self.max_depth) or not self._fits(g):
                break
            self._onload(g)
            self.stats["prefetches"] += 1
            depth += 1

    def _pre_hook(self, name):
        def hook(module, args):
            g = self.groups[name]
            if not self.traced:
                self.order.append(name)
            else:
                n = len(self.order)
                nxt = (self.cursor + 1) % n
                self.cursor = nxt if self.order[nxt] == name else self.order.index(name)
            if not g["on_gpu"]:
                self._onload(g)          # miss: synchronous-ish load on the critical path
                self.stats["misses"] += 1
            cur = torch.cuda.current_stream()
            cur.wait_event(g["event"])
            if g["key"] is None:            # fallback allocation (no ring): let the allocator track the use
                for t in g["tensors"]:
                    t.data.record_stream(cur)
            if self.measure and self.traced:
                g["t_ev"] = self._mark(cur)
            if self.timing:
                torch.cuda.synchronize()
                g["t0"] = time.perf_counter()
                g["m0"] = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
            self._prefetch()
        return hook

    def _post_hook(self, name):
        def hook(module, args, out):
            g = self.groups[name]
            if self.timing:
                torch.cuda.synchronize()
                self.times[name].append((time.perf_counter() - g["t0"]) * 1e3)
                pk = torch.cuda.max_memory_allocated()
                self.work[name] = max(self.work[name], pk - g["m0"])
                self.stats["abs_peak"] = max(self.stats["abs_peak"], pk)   # phase peak (timing resets peak stats)
            if g.get("t_ev") is not None:
                self.samples.append(("exec", name, g.pop("t_ev"), self._mark(torch.cuda.current_stream())))
            self._drop(g, torch.cuda.current_stream())
            self._prefetch()
        return hook

    def _drop(self, g, stream):
        """Point the group back at its CPU copy (weights are read-only: no D2H copy) and free its ring space
        once `stream` has finished the work queued so far."""
        if g["key"] is not None:
            ev = torch.cuda.Event()
            ev.record(stream)
            self.ring.release(g["key"], ev)
            g["key"] = None
        for t, c in zip(g["tensors"], g["cpu"]):
            t.data = c
        g["on_gpu"] = False
        self.gpu_bytes -= g["bytes"]

    def release(self):
        """Drop prefetched groups and free the ring (e.g. before VAE decode, so the VAE gets the memory)."""
        cur = torch.cuda.current_stream()
        for g in self.groups.values():
            if g["on_gpu"]:
                cur.wait_event(g["event"])
                self._drop(g, cur)
        if self.buf is not None:
            cur.wait_stream(self.copy_stream)       # the buffer is freed on `cur`, after every copy into it
            self.buf, self.ring = None, None
        self.gpu_bytes = 0

    def teardown(self, module):
        """Remove hooks and move the whole module back to CPU."""
        self.release()
        for h in self.handles:
            h.remove()
        for t in list(module.parameters()) + list(module.buffers()):
            t.data = t.data.cpu()


# ---------------------------------------------------------------- baseline modes (stock Diffusers)
def apply_baseline(pipe, mode):
    """Modes: resident | model | sequential | group_block_<N> | group_block_stream | group_leaf_stream[_lowcpu]"""
    if mode == "resident":
        pipe.to(DEV)
    elif mode == "model":
        pipe.enable_model_cpu_offload()
    elif mode == "sequential":
        pipe.enable_sequential_cpu_offload()
    elif mode == "group_block_stream":
        pipe.enable_group_offload(onload_device=DEV, offload_type="block_level", num_blocks_per_group=1,
                                  use_stream=True, record_stream=True)
    elif mode.startswith("group_block_"):
        pipe.enable_group_offload(onload_device=DEV, offload_type="block_level",
                                  num_blocks_per_group=int(mode.rsplit("_", 1)[1]))
    elif mode.startswith("group_leaf_stream"):
        pipe.enable_group_offload(onload_device=DEV, offload_type="leaf_level", use_stream=True,
                                  record_stream=True, low_cpu_mem_usage=mode.endswith("lowcpu"))
    else:
        raise ValueError(mode)


def call_kwargs(model, res, seed):
    m = MODELS[model]
    return dict(height=res, width=res, num_inference_steps=m["steps"], guidance_scale=m["guidance"],
                generator=torch.Generator("cpu").manual_seed(seed), **m["call"])


# ---------------------------------------------------------------- 3-phase runner used by planned / depth modes
class PhasedRunner:
    """Text encoders -> denoiser -> VAE, each phase with its own executor, so memory and time are
    accounted separately per component.
    plan = dict(resident=[...], window_bytes=int, pin=bool, max_depth=None|int, lookahead=None|{group: depth}),
    or a multi-resolution plan from planner.py (several inventories): then the runner re-plans for each
    resolution and adapts the lookahead online (adaptive.py)."""

    def __init__(self, pipe, model, plan, group_mb=256, te_window_bytes=2 * GB, adapt_steps=3, link=None):
        """link = dict(scale, bw_GBps) emulates a slower PCIe link for all executor copies (SlowLink)."""
        self.pipe, self.model, self.plan, self.group_mb = pipe, model, plan, group_mb
        self.slow_link = SlowLink(link["scale"], link["bw_GBps"]) if link and link["scale"] < 1 else None
        self.te_window = te_window_bytes
        force_cuda_execution_device(pipe)
        self.den = denoiser(pipe)
        self.den_ex = None
        self.te_ex = None
        self.phase = {}
        self.adapter = None
        if plan.get("multi"):
            from adaptive import Adapter
            self.adapter = Adapter(plan, adapt_steps=adapt_steps, steps=MODELS[model]["steps"])
            feas = [p for p in plan["by_res"].values() if "infeasible" not in p]
            # replaced by the per-resolution plan on the first call; pin is needed earlier by the text encoders
            self.plan = dict(pin=all(p["pin"] for p in feas) if feas else True)

    def _encode(self, prompt):
        p = self.pipe
        tes = text_encoders(p)
        if self.te_ex is None:  # built once; weights stay pinned on CPU between prompts
            self.te_ex = [PrefetchExecutor(te, split_groups(te, self.group_mb * MB), self.te_window,
                                           pin=self.plan.get("pin", True), assume_order=True,
                                           slow_link=self.slow_link) for te in tes]
            for te in tes:
                inputs_to_cuda(te)
        exs = self.te_ex
        h0 = sum(ex.stats["h2d_bytes"] for ex in exs)
        with torch.no_grad():
            pe, npe, pooled, npooled = p.encode_prompt(prompt=prompt, device=DEV, do_classifier_free_guidance=True)
            kw = dict(prompt_embeds=pe, negative_prompt_embeds=npe, pooled_prompt_embeds=pooled,
                      negative_pooled_prompt_embeds=npooled)
        for ex in exs:
            ex.release()
        self.phase["te_h2d_gb"] = (sum(ex.stats["h2d_bytes"] for ex in exs) - h0) / GB
        return kw

    def _build_den(self):
        groups = split_groups(self.den, self.group_mb * MB)
        self.den_ex = PrefetchExecutor(self.den, groups, self.plan["window_bytes"],
                                       resident=set(self.plan.get("resident", [])),
                                       pin=self.plan.get("pin", True), max_depth=self.plan.get("max_depth"),
                                       timing=self.plan.get("timing", False),
                                       lookahead=self.plan.get("lookahead") or None, order=self.plan.get("order"),
                                       slow_link=self.slow_link)

    def _ensure_den(self, res):
        ad = self.adapter
        if ad is None:
            if self.den_ex is None:
                self._build_den()
            return self.den_ex
        if self.den_ex is None or ad.needs_replan(res):
            cur = set(self.plan["resident"]) if self.den_ex is not None else None
            p = ad.plan_for(res, cur)
            if self.den_ex is None or set(p["resident"]) != cur:
                if self.den_ex is not None:          # residency changed: move weights, rebuild hooks
                    self.den_ex.teardown(self.den)
                    self.den_ex = None
                    torch.cuda.empty_cache()
                    ad.stats["rebuilds"] += 1
                self.plan = p
                self._build_den()
            else:                                    # same residency: only the window and the depths change
                self.plan = p
                self.den_ex.window = p["window_bytes"]
            ad.start(p, self.den_ex, res)
        return self.den_ex

    def _decode(self, latents, res):
        p, vae = self.pipe, self.pipe.vae
        vae.to(DEV)
        with torch.no_grad():
            latents = latents / vae.config.scaling_factor
            # SDXL's VAE overflows in fp16 (black images); like the Diffusers pipeline, decode it in fp32
            upcast = vae.dtype == torch.float16 and getattr(vae.config, "force_upcast", False)
            if upcast:
                vae.to(dtype=torch.float32)
            img = vae.decode(latents.to(vae.dtype), return_dict=False)[0]
            if upcast:
                vae.to(dtype=DTYPE)
        vae.to("cpu")
        return p.image_processor.postprocess(img, output_type="pil")[0]

    def __call__(self, prompt, res, seed):
        t = {}
        torch.cuda.synchronize(); t0 = time.perf_counter(); torch.cuda.reset_peak_memory_stats()
        kw = self._encode(prompt)
        torch.cuda.synchronize(); t["te_s"] = time.perf_counter() - t0; t["te_peak_gb"] = torch.cuda.max_memory_allocated() / GB
        t3 = time.perf_counter()
        ex = self._ensure_den(res)
        t["plan_s"] = time.perf_counter() - t3
        t1 = time.perf_counter(); torch.cuda.reset_peak_memory_stats()
        h2d0 = ex.stats["h2d_bytes"]
        args = call_kwargs(self.model, res, seed)
        with torch.no_grad():
            latents = self.pipe(**kw, **args, output_type="latent").images
        torch.cuda.synchronize()
        t["den_s"] = time.perf_counter() - t1; t["den_peak_gb"] = torch.cuda.max_memory_allocated() / GB
        t["den_h2d_gb"] = (ex.stats["h2d_bytes"] - h2d0) / GB
        ex.release()
        t2 = time.perf_counter(); torch.cuda.reset_peak_memory_stats()
        img = self._decode(latents, res)
        torch.cuda.synchronize()
        t["vae_s"] = time.perf_counter() - t2; t["vae_peak_gb"] = torch.cuda.max_memory_allocated() / GB
        t["misses"], t["prefetches"] = ex.stats["misses"], ex.stats["prefetches"]
        # pinned host memory held by our executors (text encoders + denoiser), charged to the host budget
        t["pinned_gb"] = (ex.stats["pinned_bytes"] + sum(e.stats["pinned_bytes"] for e in self.te_ex)) / GB
        # memory-path health: loads that did not fit the GPU ring, and groups pinned without cudaHostRegister
        exs = [ex] + list(self.te_ex)
        t["ring_overflow"] = sum(e.stats["ring_overflow"] for e in exs)
        t["pin_fallback"] = sum(e.stats["pin_fallback"] for e in exs)
        t["window_gb"] = ex.window / GB
        if ex.lookahead:
            t["lookahead_mean"] = sum(ex.lookahead.values()) / len(ex.lookahead)
        if self.adapter is not None:
            t.update({f"adapt_{k}": v for k, v in self.adapter.stats.items()})
            t["planned_res"] = self.plan.get("res")
        t.update({k: v for k, v in self.phase.items()})
        return img, t


def write_jsonl(path, rec):
    from jsonl import append   # locked append: safe with many array tasks writing one file
    append(path, rec)
