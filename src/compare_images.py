"""Step 7a: correctness. Same seeds -> images should match the reference (resident or model offload)."""
import argparse, glob, os
import numpy as np
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument("ref"); ap.add_argument("test"); a = ap.parse_args()
worst = 0
for f in sorted(glob.glob(f"{a.ref}/*.png")):
    g = f"{a.test}/{os.path.basename(f)}"
    if not os.path.exists(g):
        print(os.path.basename(f), "MISSING in", a.test); continue
    x = np.asarray(Image.open(f), dtype=np.int16); y = np.asarray(Image.open(g), dtype=np.int16)
    d = int(np.abs(x - y).max()); worst = max(worst, d)
    print(os.path.basename(f), "max|diff| =", d, "identical" if d == 0 else "")
if not glob.glob(f"{a.ref}/*.png"): raise SystemExit(f"no PNGs in {a.ref}")
print("WORST", worst, "(0 = bit-identical; small values can come from different kernel order)")
