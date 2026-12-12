"""Step 6: bounded prefetch planner.
Inputs : inventory JSON (per-group bytes, GPU ms, call order, workspace) + PCIe JSON + budgets.
Output : plan JSON {resident, window_bytes, pin, predicted_step_ms, ...} consumed by run_one.py --mode planned.

Model: one copy stream, groups transferred in call order (wrapping into the next step). A streamed group's
transfer may start only when the streamed groups on the GPU (current + prefetched) fit in `window` bytes.
VRAM = glue + resident + window + workspace(res) + headroom <= budget.
Host pinned = sum(streamed bytes) + text-encoder bytes <= host budget, else fall back to pageable copies.
Greedy: start all-streamed with the largest window that fits; repeatedly move to "resident" the group that
most reduces the simulated step time (each move shrinks the window by its bytes); stop when nothing helps.

python src/planner.py --inventory inv.json --pcie pcie.json --vram-gb 16 --host-gb 48 --out plan.json"""
import argparse, json

GB = 1024 ** 3


def simulate(order, g, resident, window, bw, lat, steps=3):
    """Return steady-state step time (ms) and mean exposed stall per step (ms)."""
    seq = [n for _ in range(steps) for n in order]
    streamed_pos = []          # indices in seq of streamed groups
    finish = [0.0] * len(seq)
    copy_free, c, lo, win_bytes = 0.0, 0.0, 0, 0
    step_end = []
    for i, n in enumerate(seq):
        t = g[n]["ms"]
        if n in resident:
            start = c
        else:
            b = g[n]["bytes"]
            if b > window:
                return float("inf"), float("inf")
            streamed_pos.append(i); win_bytes += b
            while win_bytes > window:            # must wait for older groups to finish & free memory
                win_bytes -= g[seq[streamed_pos[lo]]]["bytes"]; lo += 1
            free_t = finish[streamed_pos[lo - 1]] if lo > 0 else 0.0
            xfer_start = max(copy_free, free_t)
            arrive = xfer_start + lat + b / bw * 1e3
            copy_free = arrive
            start = max(c, arrive)
        c = start + t
        finish[i] = c
        if (i + 1) % len(order) == 0:
            step_end.append(c)
    step_ms = (step_end[-1] - step_end[0]) / (steps - 1)
    return step_ms, step_ms - sum(g[n]["ms"] for n in order)


def plan(inv, pcie, vram_gb, host_gb, headroom_gb=1.0, te_gb=None):
    g, order = inv["groups"], inv["order"]
    streamable = sorted(set(order))
    total_stream = sum(g[n]["bytes"] for n in streamable)
    te_gb = te_gb if te_gb is not None else sum(v for k, v in inv["components_gb"].items() if k.startswith("text"))
    fixed = (inv["resident_glue_gb"] + max(inv["den_workspace_gb"], 0) + headroom_gb) * GB
    budget = vram_gb * GB - fixed
    pin = (total_stream / GB + te_gb) <= host_gb
    link = pcie["pinned_busy" if pin else "pageable_busy"]
    bw, lat = link["bw_GBps"] * GB, link["lat_ms"]
    out = dict(vram_gb=vram_gb, host_gb=host_gb, headroom_gb=headroom_gb, pin=pin, res=inv["res"], model=inv["model"])
    if total_stream <= budget:                       # everything fits: no streaming at all
        step, stall = simulate(order, g, set(streamable), 0, bw, lat)
        return {**out, "resident": streamable, "window_bytes": 0, "predicted_step_ms": step, "predicted_stall_ms": stall}
    resident, res_bytes = set(), 0
    best = simulate(order, g, resident, budget, bw, lat)
    while True:
        cand = None
        for n in streamable:
            if n in resident or res_bytes + g[n]["bytes"] > budget:
                continue
            r = simulate(order, g, resident | {n}, budget - res_bytes - g[n]["bytes"], bw, lat)
            if r[0] < best[0] - 1e-6 and (cand is None or r[0] < cand[1][0]):
                cand = (n, r)
        if cand is None:
            break
        resident.add(cand[0]); res_bytes += g[cand[0]]["bytes"]; best = cand[1]
    if best[0] == float("inf"):
        raise SystemExit(f"Infeasible: budget {vram_gb} GB leaves {budget / GB:.2f} GB, largest group "
                         f"{max(g[n]['bytes'] for n in streamable) / GB:.2f} GB. Lower --group-mb or raise budget.")
    return {**out, "resident": sorted(resident), "window_bytes": int(budget - res_bytes),
            "predicted_step_ms": best[0], "predicted_stall_ms": best[1],
            "compute_step_ms": sum(g[n]["ms"] for n in order)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventory", required=True); ap.add_argument("--pcie", required=True)
    ap.add_argument("--vram-gb", type=float, required=True); ap.add_argument("--host-gb", type=float, default=48)
    ap.add_argument("--headroom-gb", type=float, default=1.0); ap.add_argument("--bw-scale", type=float, default=1.0,
                    help="<1 to plan for a slower link (PCIe sensitivity)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    inv, pcie = json.load(open(a.inventory)), json.load(open(a.pcie))
    for k in pcie:
        if isinstance(pcie[k], dict):
            pcie[k]["bw_GBps"] *= a.bw_scale
    p = plan(inv, pcie, a.vram_gb, a.host_gb, a.headroom_gb)
    json.dump(p, open(a.out, "w"), indent=1)
    print({k: v for k, v in p.items() if k != "resident"}, "| resident groups:", len(p["resident"]))
