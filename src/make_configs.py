"""Writes one experiment per line (model mode res budget) for SLURM job arrays.
python src/make_configs.py               # 24 GB GPU: budgets 24 16 12 8
python src/make_configs.py --gpu-gb 16   # 16 GB GPU: drops budgets above 16"""
import argparse, itertools, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--gpu-gb", type=float, default=24, help="VRAM of your GPU; budgets above it are dropped")
a = ap.parse_args()

RES = {"sdxl": [768, 1024, 1280], "flux": [512, 768, 1024]}   # = MODELS[m]["res"] in common.py
BUDGETS = [b for b in [24, 16, 12, 8] if b <= a.gpu_gb]   # GB
BASE = ["resident", "model", "sequential", "group_block_1", "group_block_2", "group_block_4",
        "group_block_stream", "group_leaf_stream", "group_leaf_stream_lowcpu"]
os.makedirs(f"{ROOT}/configs", exist_ok=True)
with open(f"{ROOT}/configs/baselines.txt", "w") as f:
    for m in RES:
        for mode, r, b in itertools.product(BASE, RES[m], BUDGETS):
            f.write(f"{m} {mode} {r} {b}\n")
with open(f"{ROOT}/configs/planned.txt", "w") as f:
    for m in RES:
        for mode, r, b in itertools.product(["planned", "planned_fill", "adaptive", "depth_1", "depth_2", "depth_4"],
                                            RES[m], BUDGETS):
            f.write(f"{m} {mode} {r} {b}\n")
        for b in BUDGETS:                       # adaptive across resolutions in one process (re-planning)
            f.write(f"{m} adaptive mix {b}\n")
for fn in ("baselines", "planned"):
    n = sum(1 for _ in open(f"{ROOT}/configs/{fn}.txt"))
    print(f"configs/{fn}.txt: {n} lines -> sbatch --array=0-{n - 1}%4 ...")
