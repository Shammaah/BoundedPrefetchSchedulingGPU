"""Steps 4/6/7: one experiment = (model, mode, resolution, VRAM budget). Appends one JSON line to --out.
modes: resident | model | sequential | group_block_<N> | group_block_stream | group_leaf_stream[_lowcpu]
       planned (needs --plan) | depth_<K> (our executor, fixed depth K, no residency: ablation)
python src/run_one.py sdxl planned 1024 16 --plan plans/sdxl_1024_16.json --out $RESULTS/runs.jsonl"""
import argparse, json, os, statistics, time, traceback
import torch
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("mode"); ap.add_argument("res", type=int); ap.add_argument("budget_gb", type=float)
ap.add_argument("--prompts", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "diffusiondb_subset.jsonl")); ap.add_argument("--n", type=int, default=10)
ap.add_argument("--plan"); ap.add_argument("--group-mb", type=int, default=256)
ap.add_argument("--save-images", default=""); ap.add_argument("--out", required=True)
ap.add_argument("--profile", action="store_true", help="wrap measured prompts in NVTX ranges for nsys")
a = ap.parse_args()

rec = dict(model=a.model, mode=a.mode, res=a.res, budget_gb=a.budget_gb, n=a.n, gpu=torch.cuda.get_device_name(0),
           job=os.environ.get("SLURM_JOB_ID"), torch=torch.__version__)
prompts = [json.loads(l)["prompt"] for l in open(a.prompts)][: a.n]
try:
    import diffusers; rec["diffusers"] = diffusers.__version__
    rec["gpu_total_gb"] = set_vram_budget(a.budget_gb)
    pipe = load_pipe(a.model)
    if a.mode == "planned" or a.mode.startswith("depth_"):
        if a.mode == "planned":
            plan = json.load(open(a.plan))
        else:   # fixed-depth ablation: no resident groups, window effectively unlimited
            plan = dict(resident=[], window_bytes=10 ** 15, pin=True, max_depth=int(a.mode.split("_")[1]))
        runner = PhasedRunner(pipe, a.model, plan, group_mb=a.group_mb)
        gen = lambda p, s: runner(p, a.res, s)
    else:
        apply_baseline(pipe, a.mode)
        def gen(p, s):
            with torch.no_grad():
                return pipe(prompt=p, **call_kwargs(a.model, a.res, s)).images[0], {}
    gen(prompts[0], 0)                                   # warm-up (also traces call order)
    torch.cuda.reset_peak_memory_stats()
    lat, phases = [], []
    for i, p in enumerate(prompts):
        if a.profile: torch.cuda.nvtx.range_push(f"prompt{i}")
        torch.cuda.synchronize(); t0 = time.perf_counter()
        img, ph = gen(p, 1000 + i)
        torch.cuda.synchronize(); lat.append(time.perf_counter() - t0); phases.append(ph)
        if a.profile: torch.cuda.nvtx.range_pop()
        if a.save_images:
            os.makedirs(a.save_images, exist_ok=True); img.save(f"{a.save_images}/{i:04d}.png")
    rec.update(status="ok", latency_s_median=statistics.median(lat), latency_s=lat, **gpu_stats(), **host_stats())
    if phases and phases[0]:
        rec["phases_median"] = {k: statistics.median(ph[k] for ph in phases) for k in phases[0]}
except torch.OutOfMemoryError:
    rec.update(status="oom", **host_stats())
except Exception as e:
    rec.update(status="error", error=repr(e), tb=traceback.format_exc()[-2000:])
write_jsonl(a.out, rec)
print(json.dumps({k: v for k, v in rec.items() if k not in ("latency_s", "tb")}, indent=1))
