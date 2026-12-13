"""Writes one experiment per line (model mode res budget [link]) for SLURM job arrays.
python src/make_configs.py               # 24 GB GPU: budgets 24 16 12 8
python src/make_configs.py --gpu-gb 16   # 16 GB GPU: drops budgets above 16
python src/make_configs.py --budgets 8 6 4   # small (laptop) GPU: own budgets (resolutions: SDXL_RES in config.sh)
Also writes configs/check.txt (4 short runs of the new code paths) at the second-largest budget."""
import argparse, itertools, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--gpu-gb", type=float, default=24, help="VRAM of your GPU; budgets above it are dropped")
ap.add_argument("--models", default=os.environ.get("MODELS", "sdxl flux"), help='e.g. "sdxl" (default: $MODELS)')
ap.add_argument("--budgets", type=float, nargs="+", help="VRAM budgets in GB (default: $P23_BUDGETS, "
                "else 24 16 12 8 up to --gpu-gb)")
a = ap.parse_args()
if not a.budgets and os.environ.get("P23_BUDGETS", "").strip():
    a.budgets = [float(x) for x in os.environ["P23_BUDGETS"].split()]

RES = {"sdxl": sorted(int(x) for x in os.environ.get("SDXL_RES", "768 1024 1280").split()),
       "flux": [512, 768, 1024]}                                # = MODELS[m]["res"] in common.py
RES = {m: r for m, r in RES.items() if m in a.models.split()}
fmt = lambda b: f"{b:g}"
BUDGETS = [fmt(b) for b in sorted(a.budgets or [b for b in [24, 16, 12, 8] if b <= a.gpu_gb], reverse=True)]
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
MID = {m: r[len(r) // 2] for m, r in RES.items()}           # middle resolution
with open(f"{ROOT}/configs/pcie.txt", "w") as f:
    for m in RES:
        for mode, link, b in itertools.product(["planned", "planned_fill", "adaptive", "depth_2"],
                                               ["0.5", "0.25", "pageable"], BUDGETS):
            f.write(f"{m} {mode} {MID[m]} {b} {link}\n")
# check runs: one per new code path, at the second-largest budget (some offloading, still feasible)
if RES:
    m0 = next(iter(RES)); r0 = RES[m0][0]; b0 = BUDGETS[1] if len(BUDGETS) > 1 else BUDGETS[0]
    with open(f"{ROOT}/configs/check.txt", "w") as f:
        f.write(f"{m0} planned {r0} {b0}\n{m0} adaptive mix {b0}\n{m0} planned {r0} {b0} 0.5\n"
                f"{m0} depth_2 {r0} {b0} pageable\n")
for fn in ("baselines", "planned", "pcie", "check"):
    n = sum(1 for _ in open(f"{ROOT}/configs/{fn}.txt"))
    print(f"configs/{fn}.txt: {n} lines -> sbatch --array=0-{n - 1}%4 ...")
