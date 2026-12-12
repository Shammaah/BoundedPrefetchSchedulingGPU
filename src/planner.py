"""Step 6: bounded prefetch planner.
Inputs : inventory JSON(s) (per-group bytes, GPU ms, call order, workspace) + PCIe JSON + budgets.
Output : plan JSON consumed by run_one.py --mode planned | planned_fill | adaptive.

Model: one copy stream, groups transferred in call order (wrapping into the next step). A streamed group's
transfer may start only when (a) the streamed groups on the GPU (current + prefetched) fit in `window` bytes and
(b) the executor has reached the group that issues it: at streamed group c the executor keeps the next
lookahead[c] streamed groups in flight.
VRAM = glue + resident + window + workspace(res) + headroom <= budget.
Host pinned = sum(streamed bytes) + text-encoder bytes <= host budget, else fall back to pageable copies.

Stage 1, residency (greedy): start all-streamed with the largest window that fits; repeatedly move to "resident"
the group that most reduces the simulated step time (each move shrinks the window by its bytes).
Stage 2, per-position prefetch depth: for each streamed group, the smallest lookahead whose measured compute time
(sum of block ms between issue and use) covers its transfer time (latency + bytes / bandwidth). Then simulate the
whole schedule (serial copy queue + window) and, while a group still stalls, issue it one group earlier,
keeping a change only if it lowers the step time. The result is the smallest depth per position that hides the
transfer, capped by memory, so fewer bytes are in flight than "fill the window" (planned_fill ablation).

One inventory  -> a plan for that resolution.
Several inventories (one per resolution) -> a multi-resolution plan: a plan per measured resolution plus a
linear-in-pixels model of workspace and per-group ms, so the runtime (adaptive.py) can re-plan for any resolution.

python src/planner.py --inventory inv.json --pcie pcie.json --vram-gb 16 --host-gb 48 --out plan.json
python src/planner.py --inventory inv/sdxl_768.json inv/sdxl_1024.json inv/sdxl_1280.json ... --out multi.json"""
import argparse, json

GB = 1024 ** 3


class Infeasible(Exception):
    pass


def xfer_ms(gn, link):
    """Transfer time of one group: measured EMA if the runtime has one, else latency + bytes / bandwidth."""
    return gn["xfer_ms"] if "xfer_ms" in gn else link["lat_ms"] + gn["bytes"] / (link["bw_GBps"] * GB) * 1e3


def simulate(order, g, resident, window, link, lookahead=None, steps=3):
    """Steady-state step time, mean exposed stall per step (ms) and stall per streamed group (last step).
    lookahead=None means "fill the window" (prefetch as far as memory allows)."""
    streamed = [n for n in order if n not in resident]
    m = len(streamed)
    seq = [n for _ in range(steps) for n in order]
    D = [min(max(lookahead.get(n, m - 1), 0), max(m - 1, 0)) for n in streamed] if lookahead is not None else None
    if D is not None and m:
        # transfers issued before the first simulated step: issued "at time 0" (warm start), like lookahead=None
        iss = []
        for u in range(m * steps):
            k = u
            for v in range(u - m + 1, u + 1):
                if v + D[v % m] >= u:
                    k = v
                    break
            iss.append(k)
    streamed_pos, ready = [], []      # seq index of each streamed occurrence; time its pre-hook runs
    finish = [0.0] * len(seq)
    copy_free, c, lo, win_bytes = 0.0, 0.0, 0, 0
    step_end, stall_last = [], {}
    for i, n in enumerate(seq):
        t = g[n]["ms"]
        if n in resident:
            start = c
        else:
            b = g[n]["bytes"]
            if b > window:
                return float("inf"), float("inf"), {}
            u = len(streamed_pos)
            streamed_pos.append(i); ready.append(c); win_bytes += b
            while win_bytes > window:            # must wait for older groups to finish & free memory
                win_bytes -= g[seq[streamed_pos[lo]]]["bytes"]; lo += 1
            free_t = finish[streamed_pos[lo - 1]] if lo > 0 else 0.0
            if D is None:
                issue_t = 0.0
            else:
                v = iss[u]
                issue_t = 0.0 if v < 0 else ready[v]
            xfer_start = max(copy_free, free_t, issue_t)
            arrive = xfer_start + xfer_ms(g[n], link)
            copy_free = arrive
            start = max(c, arrive)
            if i >= len(order) * (steps - 1):
                stall_last[n] = stall_last.get(n, 0.0) + (start - c)
        c = start + t
        finish[i] = c
        if (i + 1) % len(order) == 0:
            step_end.append(c)
    step_ms = (step_end[-1] - step_end[0]) / (steps - 1)
    return step_ms, step_ms - sum(g[n]["ms"] for n in order), stall_last


def depths_from_leads(lead, m):
    """lead[k] = how many streamed groups before k its transfer must be issued -> lookahead per position."""
    D = [0] * m
    for c in range(m):
        for t in range(c + 1, c + m):                  # targets in this or the next step (wrap-around)
            if (t - lead[t % m]) <= c:
                D[c] = max(D[c], t - c)
    return D


def choose_lookahead(order, g, resident, window, link, eps_ms=0.01, max_iter=None):
    """Stage 2: smallest per-position prefetch depth that hides each transfer, capped by the window."""
    streamed = [n for n in order if n not in resident]
    m, L = len(streamed), len(order)
    if m <= 1:
        return {n: 0 for n in streamed}
    spos = [p for p, n in enumerate(order) if n not in resident]
    # time-based initial lead: walk back from the use point until the compute in between covers the transfer
    lead = []
    for k, p in enumerate(spos):
        need, acc, hops = xfer_ms(g[streamed[k]], link), 0.0, 0
        for j in range(1, L + 1):
            q = (p - j) % L
            acc += g[order[q]]["ms"]
            if order[q] not in resident:
                hops += 1
                if acc >= need:
                    break
        lead.append(min(max(hops, 1), m - 1))

    def to_dict(D):
        out = {}
        for k, n in enumerate(streamed):
            out[n] = max(out.get(n, 0), D[k])
        return out

    D = depths_from_leads(lead, m)
    best = simulate(order, g, resident, window, link, to_dict(D))
    frozen = set()
    for _ in range(max_iter or 4 * m * m):
        cand = [(s, n) for n, s in best[2].items() if s > eps_ms and n not in frozen]
        if not cand:
            break
        _, worst = max(cand)
        ks = [k for k, n in enumerate(streamed) if n == worst]
        # Issue the stalled group one position earlier. With a serial copy queue it may be waiting behind the
        # transfers just before it, so also try moving that chain earlier (the group and its p predecessors).
        improved = False
        for p in range(m - 1):
            trial = list(lead)
            for k in ks:
                for j in range(p + 1):
                    if trial[(k - j) % m] < m - 1:
                        trial[(k - j) % m] += 1
            if trial == lead:
                break
            D2 = depths_from_leads(trial, m)
            r = simulate(order, g, resident, window, link, to_dict(D2))
            if r[0] < best[0] - 1e-6:
                lead, D, best, improved = trial, D2, r, True
                break
        if not improved:
            frozen.add(worst)                  # issuing earlier does not help: memory-bound, not depth-bound
    for k in range(m):                         # trim: chain moves may over-shoot; keep each lead minimal
        while lead[k] > 1:
            trial = list(lead); trial[k] -= 1
            D2 = depths_from_leads(trial, m)
            r = simulate(order, g, resident, window, link, to_dict(D2))
            if r[0] > best[0] + 1e-6:
                break
            lead, D, best = trial, D2, r
    return to_dict(D)


def context(inv, pcie, vram_gb, host_gb, headroom_gb=1.0, te_gb=None, reserve_workspace=True):
    """Budgets and link for one inventory (one resolution)."""
    g, order = inv["groups"], inv["order"]
    streamable = sorted(set(order))
    total_stream = sum(g[n]["bytes"] for n in streamable)
    te_gb = te_gb if te_gb is not None else sum(v for k, v in inv["components_gb"].items() if k.startswith("text"))
    fixed = inv["resident_glue_gb"] * GB
    if reserve_workspace:          # ablation --no-workspace drops workspace(res) + headroom (expect OOM at high res)
        fixed += (max(inv["den_workspace_gb"], 0) + headroom_gb) * GB
    pin = (total_stream / GB + te_gb) <= host_gb
    link = dict(pcie["pinned_busy" if pin else "pageable_busy"])
    return dict(reserve_workspace=reserve_workspace, g=g, order=order, streamable=streamable, total_stream=total_stream, budget=vram_gb * GB - fixed,
                pin=pin, link=link)


def finish_plan(ctx, inv, resident, vram_gb, host_gb, headroom_gb):
    """Stage 2 for a fixed residency + plan record (also used by the runtime to re-plan)."""
    g, order, link = ctx["g"], ctx["order"], ctx["link"]
    res_bytes = sum(g[n]["bytes"] for n in resident)
    window = int(ctx["budget"] - res_bytes)
    streamed = [n for n in ctx["streamable"] if n not in resident]
    if streamed and (window <= 0 or max(g[n]["bytes"] for n in streamed) > window):
        raise Infeasible(f"budget {vram_gb} GB leaves {ctx['budget'] / GB:.2f} GB, largest group "
                         f"{max(g[n]['bytes'] for n in ctx['streamable']) / GB:.2f} GB. Lower --group-mb or raise budget.")
    out = dict(vram_gb=vram_gb, host_gb=host_gb, headroom_gb=headroom_gb, pin=ctx["pin"], res=inv["res"],
               reserve_workspace=ctx["reserve_workspace"],
               model=inv["model"], resident=sorted(resident), compute_step_ms=sum(g[n]["ms"] for n in order),
               workspace_gb=max(inv["den_workspace_gb"], 0), resident_glue_gb=inv["resident_glue_gb"], link=link,
               order=order, groups={n: dict(bytes=g[n]["bytes"], ms=g[n]["ms"]) for n in ctx["streamable"]})
    if not streamed:                                  # everything fits: no streaming at all
        step, stall, _ = simulate(order, g, set(resident), 0, link)
        return {**out, "window_bytes": 0, "lookahead": {}, "predicted_step_ms": step, "predicted_stall_ms": stall}
    fill = simulate(order, g, set(resident), window, link)
    la = choose_lookahead(order, g, set(resident), window, link)
    step, stall, by_group = simulate(order, g, set(resident), window, link, la)
    return {**out, "window_bytes": window, "lookahead": la,
            "predicted_step_ms": step, "predicted_stall_ms": stall,
            "predicted_step_ms_fill": fill[0], "predicted_stall_ms_fill": fill[1],
            "mean_lookahead": sum(la.values()) / len(la), "max_lookahead": max(la.values())}


def plan(inv, pcie, vram_gb, host_gb, headroom_gb=1.0, te_gb=None, residency=True, reserve_workspace=True):
    """residency=False: ablation, stream every group (no resident set), still with planned depth.
    reserve_workspace=False: ablation, no workspace / headroom term in the VRAM budget."""
    ctx = context(inv, pcie, vram_gb, host_gb, headroom_gb, te_gb, reserve_workspace)
    g, order, link, budget, streamable = ctx["g"], ctx["order"], ctx["link"], ctx["budget"], ctx["streamable"]
    if not residency:
        out = finish_plan(ctx, inv, set(), vram_gb, host_gb, headroom_gb)
        return {**out, "residency_selection": False}
    if ctx["total_stream"] <= budget:
        return finish_plan(ctx, inv, set(streamable), vram_gb, host_gb, headroom_gb)
    resident, res_bytes = set(), 0
    best = simulate(order, g, resident, budget, link)
    while True:
        cand = None
        for n in streamable:
            if n in resident or res_bytes + g[n]["bytes"] > budget:
                continue
            r = simulate(order, g, resident | {n}, budget - res_bytes - g[n]["bytes"], link)
            if r[0] < best[0] - 1e-6 and (cand is None or r[0] < cand[1][0]):
                cand = (n, r)
        if cand is None:
            break
        resident.add(cand[0]); res_bytes += g[cand[0]]["bytes"]; best = cand[1]
    if best[0] == float("inf"):
        raise Infeasible(f"budget {vram_gb} GB leaves {budget / GB:.2f} GB, largest group "
                         f"{max(g[n]['bytes'] for n in streamable) / GB:.2f} GB. Lower --group-mb or raise budget.")
    return finish_plan(ctx, inv, resident, vram_gb, host_gb, headroom_gb)


# ---------------------------------------------------------------- multi-resolution model
def _fit(xs, ys):
    """Least-squares y = a + b x (proportional through 0 if only one point). Returns (a, b)."""
    if len(xs) == 1:
        return 0.0, ys[0] / xs[0]
    n, mx, my = len(xs), sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0
    return my - b * mx, b


def res_model(invs):
    """Workspace and per-group ms as linear functions of pixel count, fitted over the measured resolutions."""
    invs = sorted(invs, key=lambda i: i["res"])
    px = [i["res"] ** 2 for i in invs]
    base = invs[-1]
    return dict(model=base["model"], resolutions=[i["res"] for i in invs], order=base["order"],
                resident_glue_gb=base["resident_glue_gb"], components_gb=base["components_gb"],
                workspace_fit=_fit(px, [max(i["den_workspace_gb"], 0) for i in invs]),
                groups={n: dict(bytes=base["groups"][n]["bytes"],
                                ms_fit=_fit(px, [i["groups"][n]["ms"] for i in invs]))
                        for n in base["groups"]})


def inventory_at(rm, res):
    """Inventory-like dict at any resolution from the fitted model (used to re-plan at runtime)."""
    x = res ** 2
    ev = lambda f, lo: max(f[0] + f[1] * x, lo)
    return dict(model=rm["model"], res=res, order=rm["order"], resident_glue_gb=rm["resident_glue_gb"],
                components_gb=rm["components_gb"], den_workspace_gb=ev(rm["workspace_fit"], 0.0),
                groups={n: dict(bytes=v["bytes"], ms=ev(v["ms_fit"], 0.01)) for n, v in rm["groups"].items()})


def plan_multi(invs, pcie, vram_gb, host_gb, headroom_gb=1.0):
    by_res = {}
    for inv in invs:
        try:
            by_res[str(inv["res"])] = plan(inv, pcie, vram_gb, host_gb, headroom_gb)
        except Infeasible as e:
            by_res[str(inv["res"])] = dict(infeasible=str(e))
    return dict(multi=True, model=invs[0]["model"], vram_gb=vram_gb, host_gb=host_gb, headroom_gb=headroom_gb,
                pcie=pcie, res_model=res_model(invs), by_res=by_res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventory", required=True, nargs="+", help="one file, or one per resolution (multi plan)")
    ap.add_argument("--pcie", required=True)
    ap.add_argument("--vram-gb", type=float, required=True); ap.add_argument("--host-gb", type=float, default=48)
    ap.add_argument("--headroom-gb", type=float, default=1.0); ap.add_argument("--bw-scale", type=float, default=1.0,
                    help="<1 to plan for a slower link (PCIe sensitivity)")
    ap.add_argument("--no-residency", action="store_true", help="ablation: no resident set, stream every group")
    ap.add_argument("--no-workspace", action="store_true", help="ablation: no workspace/headroom term in the budget")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    invs, pcie = [json.load(open(f)) for f in a.inventory], json.load(open(a.pcie))
    for k in pcie:
        if isinstance(pcie[k], dict) and "bw_GBps" in pcie[k]:
            pcie[k]["bw_GBps"] *= a.bw_scale
    try:
        if len(invs) == 1:
            p = plan(invs[0], pcie, a.vram_gb, a.host_gb, a.headroom_gb,
                     residency=not a.no_residency, reserve_workspace=not a.no_workspace)
            summary = {k: v for k, v in p.items() if k not in ("resident", "lookahead", "order", "groups")}
            summary["resident_groups"] = len(p["resident"])
        else:
            p = plan_multi(invs, pcie, a.vram_gb, a.host_gb, a.headroom_gb)
            if all("infeasible" in v for v in p["by_res"].values()):
                raise Infeasible("; ".join(f"{r}: {v['infeasible']}" for r, v in p["by_res"].items()))
            summary = {r: (v.get("infeasible") or {k: v[k] for k in ("window_bytes", "predicted_step_ms",
                       "predicted_stall_ms", "mean_lookahead") if k in v}) for r, v in p["by_res"].items()}
    except Infeasible as e:
        raise SystemExit(f"Infeasible: {e}")
    json.dump(p, open(a.out, "w"), indent=1)
    print(summary)
