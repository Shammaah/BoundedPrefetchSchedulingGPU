"""Step 7: correctness over the whole grid. Every run folder in $RESULTS/images (written by 03_grid with the same
prompts and seeds) is compared with the reference of its model and resolution:
  resident at the largest budget that produced images, else `model` offload (FLUX never fits resident), else
  `sequential` offload (small GPUs, where neither fits).
Offloading only changes where weights live, so images should be bit-identical (max|diff| = 0) or differ by a few
levels from a different kernel order. Above --tol the run is flagged.

python src/check_correctness.py $RESULTS/images --out $RESULTS/correctness.csv     (CPU only, login node is fine)"""
import argparse, csv, glob, os, re
import numpy as np
from PIL import Image

NAME = re.compile(r"^([^_]+)_(.+)_(\d+)_([0-9.]+)(?:_L(.+))?$")   # model_mode_res_budget[_Llink]


def compare(ref_dir, test_dir):
    """Return (n compared, n missing, worst max|diff|, mean |diff|) over the reference PNGs."""
    n = missing = 0
    worst, means = 0, []
    for f in sorted(glob.glob(os.path.join(ref_dir, "*.png"))):
        g = os.path.join(test_dir, os.path.basename(f))
        if not os.path.exists(g):
            missing += 1
            continue
        x = np.asarray(Image.open(f), dtype=np.int16)
        y = np.asarray(Image.open(g), dtype=np.int16)
        if x.shape != y.shape:
            return n, missing, 255, 255.0
        d = np.abs(x - y)
        worst = max(worst, int(d.max())); means.append(float(d.mean())); n += 1
    return n, missing, worst, float(np.mean(means)) if means else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images"); ap.add_argument("--out", required=True)
    ap.add_argument("--tol", type=int, default=8, help="max|diff| (0-255) above which a run is flagged")
    a = ap.parse_args()
    runs = {}
    for d in sorted(glob.glob(os.path.join(a.images, "*"))):
        m = NAME.match(os.path.basename(d))
        if m and glob.glob(os.path.join(d, "*.png")):
            runs[os.path.basename(d)] = dict(dir=d, model=m[1], mode=m[2], res=m[3], budget=float(m[4]),
                                             link=m[5] or "1.0")
    refs = {}
    for name, r in runs.items():
        pref = {"resident": 3, "model": 2, "sequential": 1}
        if r["link"] != "1.0" or r["mode"] not in pref:
            continue
        key, rank = (r["model"], r["res"]), (pref[r["mode"]], r["budget"])
        if key not in refs or rank > refs[key][0]:
            refs[key] = (rank, name)
    rows = []
    for name, r in runs.items():
        ref = refs.get((r["model"], r["res"]))
        if ref is None:
            rows.append(dict(run=name, ref="", status="no reference")); continue
        if ref[1] == name:
            continue
        n, missing, worst, mean = compare(runs[ref[1]]["dir"], r["dir"])
        status = "ok" if n and worst <= a.tol and not missing else ("missing images" if missing else "differs")
        rows.append(dict(run=name, ref=ref[1], model=r["model"], mode=r["mode"], res=r["res"], budget_gb=r["budget"],
                         link=r["link"], compared=n, missing=missing, max_abs_diff=worst, mean_abs_diff=round(mean, 4),
                         status=status))
    keys = ["run", "ref", "model", "mode", "res", "budget_gb", "link", "compared", "missing", "max_abs_diff",
            "mean_abs_diff", "status"]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in keys})
    bad = [r for r in rows if r["status"] != "ok"]
    print(f"{len(rows)} runs compared, {len(bad)} not ok -> {a.out}")
    for r in bad:
        print(f"  {r['run']}: {r['status']} (max|diff| {r.get('max_abs_diff', '-')}) vs {r['ref'] or '-'}")


if __name__ == "__main__":
    main()
