"""Step 7c: generate GenEval images in the layout evaluate_images.py expects. Sharded for SLURM arrays.
python src/gen_geneval.py sdxl planned 1024 16 --plan ... --shard $SLURM_ARRAY_TASK_ID --nshards 10 --outdir DIR"""
import argparse, json, os, torch
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("mode"); ap.add_argument("res", type=int); ap.add_argument("budget_gb", type=float)
ap.add_argument("--plan"); ap.add_argument("--meta", required=True, help="geneval/prompts/evaluation_metadata.jsonl")
ap.add_argument("--samples", type=int, default=4); ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--nshards", type=int, default=1); ap.add_argument("--outdir", required=True)
ap.add_argument("--limit", type=int, default=0, help="only the first N prompts (quick check; 0 = all 553)")
a = ap.parse_args()
set_vram_budget(a.budget_gb)
pipe = load_pipe(a.model)
if a.mode in ("planned", "planned_fill", "planned_noresid", "planned_nows", "adaptive"):
    plan = json.load(open(a.plan))
    if a.mode == "planned_fill":
        plan["lookahead"] = None
    runner = PhasedRunner(pipe, a.model, plan)
    gen = lambda p, s: runner(p, a.res, s)[0]
else:
    apply_baseline(pipe, a.mode)
    gen = lambda p, s: pipe(prompt=p, **call_kwargs(a.model, a.res, s)).images[0]
lines = open(a.meta).read().splitlines()
if a.limit:
    lines = lines[:a.limit]
for idx in range(a.shard, len(lines), a.nshards):
    d = f"{a.outdir}/{idx:05d}"; os.makedirs(f"{d}/samples", exist_ok=True)
    open(f"{d}/metadata.jsonl", "w").write(lines[idx] + "\n")
    prompt = json.loads(lines[idx])["prompt"]
    for k in range(a.samples):
        out = f"{d}/samples/{k:04d}.png"
        if not os.path.exists(out):                     # resumable after time-limit kills
            with torch.no_grad():
                gen(prompt, idx * 100 + k).save(out)
