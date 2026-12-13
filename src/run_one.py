"""Steps 4/6/7: one experiment = (model, mode, resolution, VRAM budget). Appends one JSON line to --out.
modes: resident | model | sequential | group_block_<N> | group_block_stream | group_leaf_stream[_lowcpu]
       planned (needs --plan): planner residency + per-position prefetch depth (lookahead)
       planned_fill (same plan, lookahead ignored: prefetch as far as the window allows; ablation)
       planned_noresid (plan made with --no-residency: everything streamed; ablation)
       planned_nows (plan made with --no-workspace: no workspace/headroom reserved; ablation, expect OOM at high res)
       adaptive (needs a multi-resolution --plan): re-plans per resolution, adapts depth online from CUDA events
       depth_<K> (our executor, fixed depth K, no residency: ablation)
res: an integer, or "mix" = cycle the prompts through the model's resolutions in one process (re-planning test)
--link 0.5 / 0.25: emulate a PCIe link that fast relative to the measured one (our executor modes only, needs --pcie);
--link pageable: the plan was made with --host-gb 0 (pageable copies); recorded as the link label.
python src/run_one.py sdxl planned 1024 16 --plan plans/sdxl_1024_16.json --out $RESULTS/runs.jsonl
python src/run_one.py sdxl adaptive mix 12 --plan plans/sdxl_multi_12.json --out $RESULTS/runs.jsonl"""
import argparse, json, os, statistics, time, traceback
import torch
from common import *
from planner import Infeasible

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("mode"); ap.add_argument("res"); ap.add_argument("budget_gb", type=float)
ap.add_argument("--prompts", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "diffusiondb_subset.jsonl")); ap.add_argument("--n", type=int, default=10)
ap.add_argument("--plan"); ap.add_argument("--group-mb", type=int, default=256)
ap.add_argument("--save-images", default=""); ap.add_argument("--out", required=True)
ap.add_argument("--profile", action="store_true", help="wrap measured prompts in NVTX ranges for nsys")
ap.add_argument("--adapt-steps", type=int, default=3, help="adaptive: denoiser steps measured after each re-plan")
ap.add_argument("--host-gb", type=float, default=48, help="pinned host-memory budget (checked, recorded)")
ap.add_argument("--no-count", action="store_true", help="skip the extra H2D byte-counting pass")
ap.add_argument("--link", default="1.0", help="PCIe link: scale vs measured (1.0, 0.5, 0.25) or 'pageable'")
ap.add_argument("--pcie", help="pcie.json from pcie_bench.py (needed for --link < 1)")
a = ap.parse_args()
res_list = MODELS[a.model]["res"] if a.res == "mix" else [int(a.res)]
a.res = a.res if a.res == "mix" else int(a.res)

rec = dict(model=a.model, mode=a.mode, res=a.res, budget_gb=a.budget_gb, host_budget_gb=a.host_gb, link=a.link, n=a.n,
           prompts_file=os.path.basename(a.prompts),
           prompts_sha256=file_sha256(a.prompts), seeds="warm-up 0, measured 1000+i, H2D count 999",
           steps=MODELS[a.model]["steps"], guidance=MODELS[a.model]["guidance"], dtype=str(DTYPE),
           vae_tiling=os.environ.get("P23_VAE_TILING", "0") == "1", headroom_gb=float(os.environ.get("HEADROOM_GB", 1.0)), **env_info())
prompts = [json.loads(l)["prompt"] for l in open(a.prompts)][: a.n]
nv = NvmlPeak().__enter__()   # whole-device peak incl. CUDA context; started before CUDA initialises
try:
    rec["gpu_total_gb"] = set_vram_budget(a.budget_gb)
    pipe = load_pipe(a.model)
    if a.mode in ("planned", "planned_fill", "planned_noresid", "planned_nows", "adaptive") or a.mode.startswith("depth_"):
        if a.mode in ("planned", "planned_fill", "planned_noresid", "planned_nows", "adaptive"):
            plan = json.load(open(a.plan))
            if a.mode == "planned_fill":
                plan["lookahead"] = None
            if a.mode == "adaptive" and not plan.get("multi"):
                raise SystemExit("adaptive needs a multi-resolution plan (planner.py --inventory <one per res>)")
        else:   # fixed-depth ablation: no resident groups, window effectively unlimited
            plan = dict(resident=[], window_bytes=10 ** 15, pin=a.link != "pageable", max_depth=int(a.mode.split("_")[1]))
        link = None
        if a.link not in ("1.0", "1", "pageable"):
            if not a.pcie:
                raise SystemExit("--link < 1 needs --pcie")
            pc = json.load(open(a.pcie))
            link = dict(scale=float(a.link), bw_GBps=pc["pinned_busy" if plan.get("pin", True) else "pageable_busy"]["bw_GBps"])
        runner = PhasedRunner(pipe, a.model, plan, group_mb=a.group_mb, adapt_steps=a.adapt_steps, link=link)
        gen = lambda p, s, r: runner(p, r, s)
    else:
        if a.link not in ("1.0", "1"):
            raise SystemExit("--link only applies to our executor modes (planned*, adaptive, depth_K)")
        apply_baseline(pipe, a.mode)
        def gen(p, s, r):
            with torch.no_grad():
                return pipe(prompt=p, **call_kwargs(a.model, r, s)).images[0], {}
    gen(prompts[0], 0, res_list[0])                      # warm-up (also traces call order)
    torch.cuda.reset_peak_memory_stats()
    lat, phases, by_res = [], [], {}
    for i, p in enumerate(prompts):
        if a.profile: torch.cuda.nvtx.range_push(f"prompt{i}")
        torch.cuda.synchronize(); t0 = time.perf_counter()
        r = res_list[i % len(res_list)]
        img, ph = gen(p, 1000 + i, r)
        torch.cuda.synchronize(); lat.append(time.perf_counter() - t0); phases.append(ph)
        by_res.setdefault(str(r), []).append(lat[-1])
        if a.profile: torch.cuda.nvtx.range_pop()
        if a.save_images:
            os.makedirs(a.save_images, exist_ok=True); img.save(f"{a.save_images}/{i:04d}.png")
    rec.update(status="ok", latency_s_median=statistics.median(lat), latency_s=lat, **gpu_stats(), **host_stats())
    if len(res_list) > 1:
        rec["latency_s_median_by_res"] = {r: statistics.median(v) for r, v in by_res.items()}
    if phases and phases[0]:
        keys = [k for k in phases[0] if all(isinstance(ph.get(k), (int, float)) for ph in phases)]
        rec["phases_median"] = {k: statistics.median(ph[k] for ph in phases) for k in keys}
        rec["phases_last"] = {k: v for k, v in phases[-1].items() if k.startswith("adapt_")}
    if a.mode in ("planned", "planned_fill", "planned_noresid", "planned_nows", "adaptive"):   # planner predictions vs measurement (per denoiser step)
        p = runner.plan
        rec["predicted_step_ms"] = p.get("predicted_step_ms_fill" if a.mode == "planned_fill" else "predicted_step_ms")
        rec["compute_step_ms"] = p.get("compute_step_ms")
        rec["planned_link_bw_GBps"] = p.get("link", {}).get("bw_GBps")
    if phases and phases[0] and "den_s" in phases[0]:
        rec["den_step_ms"] = statistics.median(ph["den_s"] for ph in phases) * 1e3 / MODELS[a.model]["steps"]
    # pinned host memory: our executors' own accounting, else the pinned allocator's peak (Diffusers baselines)
    pinned = rec.get("phases_median", {}).get("pinned_gb", rec.get("pinned_alloc_peak_gb"))
    if pinned is not None:
        rec["pinned_gb"] = pinned
        rec["pinned_within_budget"] = pinned <= a.host_gb
    if not a.no_count:   # separate pass (after latency/peaks are recorded, outside NVTX ranges): bytes per image
        with H2DCounter() as hc:
            gen(prompts[0], 999, res_list[0])
            torch.cuda.synchronize()
        rec.update(h2d_gb_per_image=hc.bytes / GB, h2d_pinned_gb_per_image=hc.pinned_bytes / GB,
                   h2d_copies_per_image=hc.copies)
except Infeasible as e:
    rec.update(status="infeasible", error=str(e))
except torch.OutOfMemoryError:
    rec.update(status="oom", **host_stats())
except Exception as e:
    rec.update(status="error", error=repr(e), tb=traceback.format_exc()[-2000:])
nv.__exit__()
rec.update(nv.stats())
write_jsonl(a.out, rec)
print(json.dumps({k: v for k, v in rec.items() if k not in ("latency_s", "tb")}, indent=1))
