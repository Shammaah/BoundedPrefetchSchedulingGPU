"""Step 8: merge results into CSV tables and plots."""
import argparse, json, os
import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument("runs"); ap.add_argument("--outdir", required=True); a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)
df = pd.json_normalize([json.loads(l) for l in open(a.runs)])
df["res"] = df["res"].astype(str)          # "mix" rows (adaptive across resolutions) next to integer resolutions
df.drop(columns=[c for c in ("latency_s", "tb") if c in df], errors="ignore").to_csv(f"{a.outdir}/all_runs.csv", index=False)
ok = df[df.status == "ok"]
for (m, r), d in ok.groupby(["model", "res"]):
    t = d.pivot_table(index="budget_gb", columns="mode", values="latency_s_median")
    t.to_csv(f"{a.outdir}/latency_{m}_{r}.csv")
    ax = t.plot(marker="o", logy=True, title=f"{m} {r}px: latency vs VRAM budget"); ax.set_ylabel("s / image")
    plt.savefig(f"{a.outdir}/latency_{m}_{r}.png", dpi=150, bbox_inches="tight"); plt.close()
# transfer bytes and pinned host memory (all modes), next to latency and peak GPU memory
cols = [c for c in ("model", "mode", "res", "budget_gb", "latency_s_median", "peak_reserved_gb", "maxrss_gb",
                    "pinned_gb", "host_budget_gb", "pinned_within_budget", "h2d_gb_per_image",
                    "h2d_pinned_gb_per_image", "phases_median.den_h2d_gb", "phases_median.te_h2d_gb") if c in ok]
mem = ok[cols].copy()
# copy/compute overlap from nsys traces (slurm/04_profile.sbatch -> overlap.jsonl next to runs.jsonl)
ov_path = os.path.join(os.path.dirname(os.path.abspath(a.runs)), "overlap.jsonl")
if os.path.exists(ov_path):
    ov = pd.DataFrame([json.loads(l) for l in open(ov_path)])
    ov["res"] = ov["res"].astype(str)
    ov = ov.drop_duplicates(["model", "mode", "res", "budget_gb"], keep="last")
    ov = ov[["model", "mode", "res", "budget_gb", "overlap_pct", "exposed_h2d_ms", "h2d_ms", "h2d_gb"]].rename(
        columns={"h2d_gb": "nsys_h2d_gb_per_image", "h2d_ms": "nsys_h2d_ms_per_image",
                 "exposed_h2d_ms": "nsys_exposed_h2d_ms_per_image"})
    mem = mem.merge(ov, on=["model", "mode", "res", "budget_gb"], how="left")
mem.sort_values(["model", "res", "budget_gb", "mode"]).to_csv(f"{a.outdir}/transfer_memory_overlap.csv", index=False)
if "pinned_within_budget" in mem and (mem.pinned_within_budget == False).any():
    print("WARNING: pinned host memory over budget in:\n",
          mem[mem.pinned_within_budget == False][["model", "mode", "res", "budget_gb", "pinned_gb"]].to_string())
oom = df.pivot_table(index=["model", "res", "budget_gb"], columns="mode", values="status", aggfunc="first")
oom.to_csv(f"{a.outdir}/status_grid.csv"); print(oom.to_string())
