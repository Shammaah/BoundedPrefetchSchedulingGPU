"""Step 8: merge results into CSV tables and plots."""
import argparse, json, os
import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument("runs"); ap.add_argument("--outdir", required=True); a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)
df = pd.json_normalize([json.loads(l) for l in open(a.runs)])
df.drop(columns=[c for c in ("latency_s", "tb") if c in df], errors="ignore").to_csv(f"{a.outdir}/all_runs.csv", index=False)
ok = df[df.status == "ok"]
for (m, r), d in ok.groupby(["model", "res"]):
    t = d.pivot_table(index="budget_gb", columns="mode", values="latency_s_median")
    t.to_csv(f"{a.outdir}/latency_{m}_{r}.csv")
    ax = t.plot(marker="o", logy=True, title=f"{m} {r}px: latency vs VRAM budget"); ax.set_ylabel("s / image")
    plt.savefig(f"{a.outdir}/latency_{m}_{r}.png", dpi=150, bbox_inches="tight"); plt.close()
oom = df.pivot_table(index=["model", "res", "budget_gb"], columns="mode", values="status", aggfunc="first")
oom.to_csv(f"{a.outdir}/status_grid.csv"); print(oom.to_string())
