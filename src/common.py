"""Shared code: model loading, VRAM budget, offload modes, metrics, and the bounded prefetch executor."""
import json, os, resource, time
from collections import defaultdict

import psutil
import torch

GB = 1024 ** 3
MB = 1024 ** 2
DTYPE = torch.bfloat16  # one precision for every run (project rule)
DEV = torch.device("cuda")

MODELS = {
    # fits whole on a 16-24 GB GPU -> has a fully-resident baseline
    "sdxl": dict(repo="stabilityai/stable-diffusion-xl-base-1.0", steps=30, guidance=5.0, call={},
                 res=[768, 1024, 1280]),
    # ~33 GB of bf16 weights -> must offload; also stresses the 64 GB host-RAM budget
    "flux": dict(repo="black-forest-labs/FLUX.1-schnell", steps=4, guidance=0.0,
                 call=dict(max_sequence_length=256), res=[512, 768, 1024]),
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
    pipe = DiffusionPipeline.from_pretrained(MODELS[model]["repo"], torch_dtype=DTYPE)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def denoiser(pipe):
    return pipe.transformer if getattr(pipe, "transformer", None) is not None else pipe.unet


def text_encoders(pipe):
    return [m for m in (getattr(pipe, "text_encoder", None), getattr(pipe, "text_encoder_2", None)) if m is not None]


def nbytes(module):
    return sum(t.numel() * t.element_size() for t in list(module.parameters()) + list(module.buffers()))


def split_groups(module, max_bytes, prefix="", out=None):
    """Split a model into offload groups of at most ~max_bytes, following the module tree."""
    out = [] if out is None else out
    kids = list(module.named_children())
    size = nbytes(module)
    if size <= max_bytes or not kids:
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


def gpu_stats():
    return {"peak_alloc_gb": torch.cuda.max_memory_allocated() / GB,
            "peak_reserved_gb": torch.cuda.max_memory_reserved() / GB}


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
class PrefetchExecutor:
    """Streams groups of a module CPU(pinned) -> GPU on a side CUDA stream.

    * resident groups (and any params not in a group) live on the GPU,
    * streamed groups are copied in just before use and dropped right after,
    * prefetching walks ahead in the traced call order (wrapping into the next denoising step)
      while the bytes of streamed groups on the GPU stay <= window_bytes  (the VRAM budget for streaming),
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
            cpu = [t.data.cpu() for t in ts]
            if pin:   # already pinned when an executor is rebuilt (re-plan): reuse, never double the pinned bytes
                cpu = [c if c.is_pinned() else c.pin_memory() for c in cpu]
                self.stats["pinned_bytes"] += b
            for t, c in zip(ts, cpu):
                t.data = c
                streamed_ids.add(id(t))
            self.groups[name] = dict(name=name, tensors=ts, cpu=cpu, bytes=b, event=None, on_gpu=False)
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
        self.handles.append(module.register_forward_pre_hook(self._top_pre))
        if assume_order:  # run-once modules (text encoders): registration order ~ execution order
            self.order, self.traced = list(self.groups), True
        elif order is not None:  # call order known from the inventory (rebuilds): skip the slow tracing forward
            known = [n for n in order if n in self.groups]
            if set(known) == set(self.groups):
                self.order, self.traced = known, True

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
        with torch.cuda.stream(self.copy_stream):
            s = self._mark(self.copy_stream) if self.measure and self.traced else None
            for t, c in zip(g["tensors"], g["cpu"]):
                t.data = c.to(DEV, non_blocking=self.pin)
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
            if self.gpu_bytes + g["bytes"] > self.window or (self.max_depth and depth >= self.max_depth):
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
            for t in g["tensors"]:
                t.data.record_stream(cur)   # memory is reused only after compute finishes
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
            for t, c in zip(g["tensors"], g["cpu"]):
                t.data = c            # drop the GPU copy (weights are read-only: no D2H copy needed)
            g["on_gpu"] = False
            self.gpu_bytes -= g["bytes"]
            self._prefetch()
        return hook

    def release(self):
        """Drop prefetched groups (e.g. before VAE decode)."""
        for g in self.groups.values():
            if g["on_gpu"]:
                torch.cuda.current_stream().wait_event(g["event"])
                for t, c in zip(g["tensors"], g["cpu"]):
                    t.data = c
                g["on_gpu"] = False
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
        exs = self.te_ex
        h0 = sum(ex.stats["h2d_bytes"] for ex in exs)
        with torch.no_grad():
            if self.model == "flux":
                pe, pooled, _ = p.encode_prompt(prompt=prompt, prompt_2=None, device=DEV,
                                                max_sequence_length=MODELS["flux"]["call"]["max_sequence_length"])
                kw = dict(prompt_embeds=pe, pooled_prompt_embeds=pooled)
            else:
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
            if self.model == "flux":
                latents = p._unpack_latents(latents, res, res, p.vae_scale_factor)
                latents = latents / vae.config.scaling_factor + vae.config.shift_factor
            else:
                latents = latents / vae.config.scaling_factor
            img = vae.decode(latents.to(vae.dtype), return_dict=False)[0]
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
