"""Step 8: merge results into CSV tables, plots and a short analysis.

python src/collect.py $RESULTS/runs.jsonl --outdir $RESULTS/report
Reads next to runs.jsonl, if present: overlap.jsonl (04_profile), correctness.csv (check_correctness.py),
inventory/*.json and pcie.json (for the offload-dominance analysis).

Outputs
  latency_<model>_<res>.csv/png        latency vs VRAM budget per mode (measured link only)
  transfer_memory_overlap.csv          H2D bytes, pinned memory vs host budget, nsys overlap
  budget_compliance.csv                peak reserved GPU memory vs VRAM budget, pinned vs host budget, planner OOMs
  prediction.csv / prediction.png      planner-predicted vs measured denoiser step time
  pcie_latency.csv / pcie_<model>.png  latency vs PCIe link (1.0, 0.5, 0.25 emulated, pageable)
  plans_vs_link.csv / .png             how the planner's residency and prefetch depth shift as the link slows
  min_budget.csv                       smallest VRAM budget each method survives, per model and resolution
  offload_dominance.csv / .png         transfer-to-compute ratio vs slowdown, and the regime of each run
  summary.md                           short written summary of all of the above
  status_grid.csv                      ok / oom / infeasible per config"""
import argparse, glob, json, os, re
import numpy as np
import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

STEPS = {"sdxl": 30}          # = MODELS[m]["steps"] in common.py (kept here so this runs without torch)
LINKS = ["1.0", "0.5", "0.25", "pageable"]
KEY = ["model", "mode", "res", "budget_gb", "link"]

ap = argparse.ArgumentParser(); ap.add_argument("runs"); ap.add_argument("--outdir", required=True)
ap.add_argument("--slow", type=float, default=1.25, help="slowdown vs resident above which a run counts as slowed")
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)
here = os.path.dirname(os.path.abspath(a.runs))
out = lambda f: os.path.join(a.outdir, f)

df = pd.json_normalize([json.loads(l) for l in open(a.runs)])
df["res"] = df["res"].astype(str)          # "mix" rows (adaptive across resolutions) next to integer resolutions
df["link"] = df["link"].fillna("1.0").astype(str).replace({"1": "1.0"}) if "link" in df else "1.0"
df.drop(columns=[c for c in ("latency_s", "tb") if c in df], errors="ignore").to_csv(out("all_runs.csv"), index=False)
ok = df[df.status == "ok"].copy()
col = lambda d, c: d[c] if c in d else pd.Series(np.nan, index=d.index)
report = ["# Results summary\n"]

# ---------------------------------------------------------------- latency vs budget (measured link)
for (m, r), d in ok[ok.link == "1.0"].groupby(["model", "res"]):
    t = d.pivot_table(index="budget_gb", columns="mode", values="latency_s_median")
    t.to_csv(out(f"latency_{m}_{r}.csv"))
    ax = t.plot(marker="o", logy=True, title=f"{m} {r}px: latency vs VRAM budget"); ax.set_ylabel("s / image")
    plt.savefig(out(f"latency_{m}_{r}.png"), dpi=150, bbox_inches="tight"); plt.close()

# ---------------------------------------------------------------- transfer bytes, pinned memory, overlap
cols = [c for c in KEY + ["latency_s_median", "peak_reserved_gb", "nvml_peak_ours_gb", "maxrss_gb", "pinned_gb", "host_budget_gb",
                          "pinned_within_budget", "h2d_gb_per_image", "h2d_pinned_gb_per_image",
                          "phases_median.den_h2d_gb", "phases_median.te_h2d_gb"] if c in ok]
mem = ok[cols].copy()
ov_path = os.path.join(here, "overlap.jsonl")
if os.path.exists(ov_path):
    ov = pd.DataFrame([json.loads(l) for l in open(ov_path)])
    ov["res"] = ov["res"].astype(str)
    ov["link"] = ov["link"].fillna("1.0").astype(str) if "link" in ov else "1.0"
    ov = ov.drop_duplicates(KEY, keep="last")
    ov = ov[KEY + ["overlap_pct", "exposed_h2d_ms", "h2d_ms", "h2d_gb"]].rename(
        columns={"h2d_gb": "nsys_h2d_gb_per_image", "h2d_ms": "nsys_h2d_ms_per_image",
                 "exposed_h2d_ms": "nsys_exposed_h2d_ms_per_image"})
    mem = mem.merge(ov, on=KEY, how="left")
mem.sort_values(KEY).to_csv(out("transfer_memory_overlap.csv"), index=False)

# ---------------------------------------------------------------- budget compliance
bc = df[[c for c in KEY + ["status", "peak_reserved_gb", "nvml_peak_ours_gb", "nvml_other_gb", "pinned_gb",
                            "host_budget_gb"] if c in df]].copy()
bc["vram_over"] = (bc.budget_gb > 0) & (col(bc, "peak_reserved_gb") > bc.budget_gb + 0.01)
bc["pinned_over"] = col(bc, "pinned_gb") > col(bc, "host_budget_gb")
ours = bc["mode"].isin(["planned", "planned_fill", "adaptive"])   # not the ablations: they may OOM by design
bc["planner_oom"] = ours & (bc.status == "oom")          # the planner promised a fit: any OOM is a planner bug
bc.to_csv(out("budget_compliance.csv"), index=False)
bad = bc[bc.vram_over | bc.pinned_over | bc.planner_oom]
report.append(f"## Budget compliance\n{len(bc)} runs; {int(bc.vram_over.sum())} over the VRAM budget, "
              f"{int(bc.pinned_over.sum())} over the pinned host budget, {int(bc.planner_oom.sum())} OOMs in planned/"
              f"adaptive modes (planner bugs).\n")
if len(bad):
    print("BUDGET VIOLATIONS:\n", bad.to_string())
    report.append("```\n" + bad.to_string() + "\n```\n")

# ---------------------------------------------------------------- planner prediction vs measurement
if "predicted_step_ms" in ok and "den_step_ms" in ok:
    pr = ok.dropna(subset=["predicted_step_ms", "den_step_ms"])[
        KEY + ["predicted_step_ms", "den_step_ms", "compute_step_ms"]].copy()
    pr["error_pct"] = 100 * (pr.den_step_ms - pr.predicted_step_ms) / pr.predicted_step_ms
    pr.to_csv(out("prediction.csv"), index=False)
    if len(pr):
        report.append(f"## Planner prediction\nMedian |error| of predicted denoiser step time: "
                      f"{pr.error_pct.abs().median():.1f}% over {len(pr)} runs "
                      f"(positive = slower than predicted).\n")
        fig, ax = plt.subplots()
        for mode, d in pr.groupby("mode"):
            ax.scatter(d.predicted_step_ms, d.den_step_ms, label=mode, s=14)
        lim = [pr[["predicted_step_ms", "den_step_ms"]].min().min(), pr[["predicted_step_ms", "den_step_ms"]].max().max()]
        ax.plot(lim, lim, "k--", lw=1); ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("predicted ms / step"); ax.set_ylabel("measured ms / step"); ax.legend()
        plt.savefig(out("prediction.png"), dpi=150, bbox_inches="tight"); plt.close()

# ---------------------------------------------------------------- PCIe sensitivity
pc = ok[ok.res != "mix"]
pcie_cfg = pc[pc.link != "1.0"][["model", "res", "budget_gb"]].drop_duplicates()
if len(pcie_cfg):
    sub = pc.merge(pcie_cfg, on=["model", "res", "budget_gb"])
    t = sub.pivot_table(index=["model", "res", "budget_gb", "mode"], columns="link", values="latency_s_median")
    t = t[[l for l in LINKS if l in t.columns]]
    t.to_csv(out("pcie_latency.csv"))
    for m, d in t.groupby(level="model"):
        budgets = sorted(d.index.get_level_values("budget_gb").unique())
        fig, axs = plt.subplots(1, len(budgets), figsize=(4 * len(budgets), 3.5), squeeze=False)
        for ax, b in zip(axs[0], budgets):
            x = d.xs(b, level="budget_gb").droplevel(["model", "res"])
            for mode, row in x.iterrows():
                ax.plot(list(row.index), row.values, marker="o", label=mode)
            ax.set_title(f"{m}, {b:g} GB"); ax.set_xlabel("PCIe link (x measured)"); ax.set_yscale("log")
        axs[0][0].set_ylabel("s / image"); axs[0][-1].legend(fontsize=7)
        plt.savefig(out(f"pcie_{m}.png"), dpi=150, bbox_inches="tight"); plt.close()

# ---------------------------------------------------------------- smallest budget each method survives
st = df[(df.link == "1.0") & (df.res != "mix")]
if len(st):
    surv = st[st.status == "ok"].groupby(["model", "res", "mode"]).budget_gb.min().unstack("mode")
    surv.to_csv(out("min_budget.csv"))
    report.append("## Smallest VRAM budget each method survives (GB, measured link)\n```\n" + surv.to_string() + "\n```\n")

# ---------------------------------------------------------------- how plans shift with the link (plans/*.json)
PLAN = re.compile(r"^([^_]+)_(\d+)_([0-9.]+)(?:_L([^_]+))?(?:_(noresid|nows))?\.json$")
prow = []
for f in glob.glob(os.path.join(here, "plans", "*.json")):
    mt = PLAN.match(os.path.basename(f))
    if not mt:
        continue                                  # multi-resolution plans (adaptive) are not per link
    p = json.load(open(f))
    res_b = sum(p["groups"][n]["bytes"] for n in p.get("resident", []) if n in p.get("groups", {}))
    prow.append(dict(model=mt[1], res=mt[2], budget_gb=float(mt[3]), link=mt[4] or "1.0", variant=mt[5] or "planned",
                     pin=p.get("pin"), resident_groups=len(p.get("resident", [])), resident_gb=res_b / 1024 ** 3,
                     window_gb=p.get("window_bytes", 0) / 1024 ** 3, mean_lookahead=p.get("mean_lookahead"),
                     max_lookahead=p.get("max_lookahead"), predicted_step_ms=p.get("predicted_step_ms"),
                     predicted_stall_ms=p.get("predicted_stall_ms"), compute_step_ms=p.get("compute_step_ms")))
if prow:
    pv = pd.DataFrame(prow)
    pv["link"] = pd.Categorical(pv.link, [l for l in LINKS if l in set(pv.link)] +
                                sorted(set(pv.link) - set(LINKS)), ordered=True)
    pv = pv.sort_values(["model", "res", "variant", "budget_gb", "link"])
    pv.to_csv(out("plans_vs_link.csv"), index=False)
    base = pv[(pv.variant == "planned")]
    multi = base.groupby(["model", "res"]).link.nunique()
    keys = [k for k, n in multi.items() if n > 1]
    if keys:
        fig, axs = plt.subplots(2, len(keys), figsize=(5 * len(keys), 6), squeeze=False)
        for j, (m, r) in enumerate(keys):
            d = base[(base.model == m) & (base.res == r)]
            for b, db in d.groupby("budget_gb"):
                axs[0][j].plot(db.link.astype(str), db.resident_gb, marker="o", label=f"{b:g} GB")
                axs[1][j].plot(db.link.astype(str), db.mean_lookahead, marker="o", label=f"{b:g} GB")
            axs[0][j].set_title(f"{m} {r}px"); axs[0][j].set_ylabel("resident weights (GB)")
            axs[1][j].set_ylabel("mean prefetch depth"); axs[1][j].set_xlabel("PCIe link (x measured)")
            axs[0][j].legend(fontsize=7)
        plt.savefig(out("plans_vs_link.png"), dpi=150, bbox_inches="tight"); plt.close()

# ---------------------------------------------------------------- when does offload dominate?
# R = time to move this run's H2D bytes over its link / denoiser compute time (inventory, same model+res).
# R >= 1: even perfect overlap cannot hide the transfers -> offload dominates (transfer-bound).
# R < 1 but slowdown vs resident > --slow: transfers were hideable but are not hidden (schedule-bound).
inv = {}
for f in glob.glob(os.path.join(here, "inventory", "*.json")):
    j = json.load(open(f)); inv[(j["model"], str(j["res"]))] = j
pcie_path = os.path.join(here, "pcie.json")
if inv and os.path.exists(pcie_path) and "h2d_gb_per_image" in ok:
    pcie = json.load(open(pcie_path))
    d = ok[(ok.res != "mix")].copy()
    d["compute_ms"] = [inv[(m, r)]["step_compute_ms"] * STEPS[m] if (m, r) in inv else np.nan
                       for m, r in zip(d.model, d.res)]

    def bw(row):
        pinned = row.get("h2d_pinned_gb_per_image", 0) >= 0.5 * row["h2d_gb_per_image"]
        if row["link"] == "pageable" or not pinned:
            return pcie["pageable_busy"]["bw_GBps"]
        return pcie["pinned_busy"]["bw_GBps"] * float(row["link"])
    d["link_GBps"] = d.apply(bw, axis=1)
    d["transfer_ms"] = d.h2d_gb_per_image / d.link_GBps * 1e3
    d["R"] = d.transfer_ms / d.compute_ms
    ref = d[(d["mode"] == "resident") & (d.link == "1.0")].groupby(["model", "res"]).latency_s_median.min()
    d["ref_resident_s"] = [ref.get((m, r), np.nan) for m, r in zip(d.model, d.res)]
    d["slowdown"] = d.latency_s_median / d.ref_resident_s
    d["lower_bound_slowdown"] = np.maximum(1, d.R)       # ideal overlap, compute-only reference

    def regime(row):
        if row["R"] < 0.05:
            return "no offload"
        if row["R"] >= 1:
            return "transfer-bound"
        if np.isfinite(row["slowdown"]) and row["slowdown"] > a.slow:
            return "schedule-bound"
        return "hidden" if np.isfinite(row["slowdown"]) else "hideable (no resident ref)"
    d["regime"] = d.apply(regime, axis=1)
    cols = KEY + ["latency_s_median", "ref_resident_s", "slowdown", "h2d_gb_per_image", "link_GBps",
                  "transfer_ms", "compute_ms", "R", "lower_bound_slowdown", "regime"]
    d[cols].sort_values(KEY).to_csv(out("offload_dominance.csv"), index=False)

    fig, axs = plt.subplots(1, d.model.nunique(), figsize=(6 * d.model.nunique(), 4.5), squeeze=False)
    for ax, (m, dm) in zip(axs[0], d.groupby("model")):
        y = dm.slowdown if dm.slowdown.notna().any() else dm.latency_s_median * 1e3 / dm.compute_ms
        for mode, dd in dm.assign(y=y).groupby("mode"):
            ax.scatter(dd.R.clip(lower=1e-3), dd.y, label=mode, s=14)
        xs = np.logspace(-3, max(1, np.log10(max(d.R.max(), 10))), 50)
        ax.plot(xs, np.maximum(1, xs), "k--", lw=1, label="ideal overlap")
        ax.axvline(1, color="grey", lw=0.8)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("R = transfer time / compute time")
        ax.set_ylabel("slowdown vs resident" if dm.slowdown.notna().any() else "latency / compute")
        ax.set_title(f"{m}: when offload dominates"); ax.legend(fontsize=7)
    plt.savefig(out("offload_dominance.png"), dpi=150, bbox_inches="tight"); plt.close()

    report.append("## When offload dominates\nR = H2D bytes / link bandwidth / denoiser compute. "
                  "R >= 1: transfer-bound (no schedule can hide it). R < 1 with slowdown > "
                  f"{a.slow:g}x vs resident: schedule-bound (hideable, not hidden).\n")
    cnt = d.groupby(["model", "mode", "regime"]).size().unstack(fill_value=0)
    report.append("```\n" + cnt.to_string() + "\n```\n")
    for (m, r), g in d[d.link == "1.0"].groupby(["model", "res"]):
        tb = g[g.regime == "transfer-bound"]
        if len(tb):
            report.append(f"- {m} {r}px: transfer-bound at budgets <= {tb.budget_gb.max():g} GB "
                          f"(modes: {', '.join(sorted(tb['mode'].unique()))}).")
    report.append("")

# ---------------------------------------------------------------- correctness (check_correctness.py)
cc_path = os.path.join(here, "correctness.csv")
if os.path.exists(cc_path):
    cc = pd.read_csv(cc_path)
    fail = cc[cc.status != "ok"]
    report.append(f"## Correctness\n{len(cc)} run folders compared with their reference; {len(fail)} not ok "
                  f"(see correctness.csv). Worst max|diff| = {cc.max_abs_diff.max():.0f}.\n")

oom = df.pivot_table(index=["model", "res", "budget_gb", "link"], columns="mode", values="status", aggfunc="first")
oom.to_csv(out("status_grid.csv")); print(oom.to_string())
open(out("summary.md"), "w").write("\n".join(report))
print("\n".join(report))
