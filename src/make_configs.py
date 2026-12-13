"""Writes one experiment per line (model mode res budget [link]) for SLURM job arrays.
python src/make_configs.py               # 24 GB GPU: budgets 24 16 12 8
python src/make_configs.py --gpu-gb 16   # 16 GB GPU: drops budgets above 16"""
import argparse, itertools, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--gpu-gb", type=float, default=24, help="VRAM of your GPU; budgets above it are dropped")
ap.add_argument("--models", default=os.environ.get("MODELS", "sdxl flux"), help='e.g. "sdxl" (default: $MODELS)')
a = ap.parse_args()

RES = {"sdxl": [768, 1024, 1280], "flux": [512, 768, 1024]}   # = MODELS[m]["res"] in common.py
RES = {m: r for m, r in RES.items() if m in a.models.split()}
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
        for mode, r, b in itertools.product(["planned", "planned_fill", "planned_noresid", "planned_nows",
                                             "adaptive", "depth_1", "depth_2", "depth_4"],
                                            RES[m], BUDGETS):
            f.write(f"{m} {mode} {r} {b}\n")
        for b in BUDGETS:                       # adaptive across resolutions in one process (re-planning)
            f.write(f"{m} adaptive mix {b}\n")
# PCIe sensitivity: middle resolution, every budget, slower emulated links and pageable copies (5th field = link).
# planned is re-planned for the slower link (--bw-scale); adaptive starts from the nominal-link plan and must learn it.
MID = {"sdxl": 1024, "flux": 768}
with open(f"{ROOT}/configs/pcie.txt", "w") as f:
    for m in RES:
        for mode, link, b in itertools.product(["planned", "planned_fill", "adaptive", "depth_2"],
                                               ["0.5", "0.25", "pageable"], BUDGETS):
            f.write(f"{m} {mode} {MID[m]} {b} {link}\n")
for fn in ("baselines", "planned", "pcie"):
    n = sum(1 for _ in open(f"{ROOT}/configs/{fn}.txt"))
    print(f"configs/{fn}.txt: {n} lines -> sbatch --array=0-{n - 1}%4 ...")
