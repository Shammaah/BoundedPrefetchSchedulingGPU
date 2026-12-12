"""Step 3: memory + time inventory per component and per denoiser group, at one resolution.
Runs with window=0 (no prefetch) and synchronous timing, so each group's GPU time and workspace are isolated.
python src/inventory.py --model sdxl --res 1024 --out $RESULTS/inventory/sdxl_1024.json"""
import argparse, json, os
import numpy as np, torch
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--res", type=int, required=True)
ap.add_argument("--group-mb", type=int, default=256); ap.add_argument("--out", required=True)
a = ap.parse_args()

pipe = load_pipe(a.model)
den = denoiser(pipe)
inv = {"model": a.model, "res": a.res, "group_mb": a.group_mb, "gpu": torch.cuda.get_device_name(0),
       "components_gb": {"denoiser": nbytes(den) / GB, "vae": nbytes(pipe.vae) / GB,
                         **{f"text_encoder_{i}": nbytes(te) / GB for i, te in enumerate(text_encoders(pipe))}}}
run = PhasedRunner(pipe, a.model, dict(window_bytes=0, timing=True), group_mb=a.group_mb)
for seed in (0, 1):                               # seed 0 = warm-up/trace, seed 1 = measured
    _, ph = run("a photo of a red bicycle next to a wooden bench", a.res, seed)
ex = run.den_ex
steps = MODELS[a.model]["steps"]
inv["phases"] = ph
inv["resident_glue_gb"] = ex.stats["resident_bytes"] / GB
inv["order"] = ex.order                            # call order within ONE denoiser forward (= one step)
inv["groups"] = {n: {"bytes": g["bytes"],
                     "ms": float(np.median(ex.times[n][len(ex.times[n]) // 2:])),  # skip warm-up calls
                     "workspace_bytes": ex.work[n]} for n, g in ex.groups.items()}
max_g = max(g["bytes"] for g in ex.groups.values())
inv["den_peak_gb"] = ex.stats["abs_peak"] / GB
inv["den_workspace_gb"] = inv["den_peak_gb"] - inv["resident_glue_gb"] - max_g / GB
inv["step_compute_ms"] = sum(inv["groups"][n]["ms"] for n in ex.order)
inv["step_bytes_gb"] = sum(inv["groups"][n]["bytes"] for n in ex.order) / GB
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(inv, open(a.out, "w"), indent=1)
print(json.dumps({k: v for k, v in inv.items() if k not in ("groups", "order")}, indent=1))
