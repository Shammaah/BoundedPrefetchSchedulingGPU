"""Runtime adaptation of the bounded prefetch plan (run_one.py --mode adaptive, plan from several inventories).

Two mechanisms:
1. Re-plan on resolution change. Workspace and per-group compute time depend on resolution. For a measured
   resolution the planner uses that inventory; for any other it uses the linear-in-pixels fit stored in the
   multi-resolution plan. Hysteresis: if the current resident set is still feasible, keep it (only the window
   and lookahead change, no weight moves) unless the fresh plan saves more time over one prompt
   (step-time gain x `steps`) than moving the weights whose residency changes costs (bytes / pageable bandwidth).
2. Online correction of t_exec / t_xfer. For the first `adapt_steps` denoiser forwards after a (re-)plan,
   the executor records CUDA events around every group's compute and every transfer (no synchronisation;
   finished events are read at the next step). An EMA updates the per-group estimates, and the per-position
   lookahead is re-chosen with the measured numbers, so the schedule follows the real link and contention.
   Measured transfer times also feed the next residency re-plan (at the next resolution change, or at the
   next prompt if they drift more than `drift_tol` from the PCIe benchmark)."""
import time

from planner import Infeasible, choose_lookahead, context, finish_plan, inventory_at, plan as full_plan, xfer_ms


class Adapter:
    def __init__(self, multi, adapt_steps=3, alpha=0.5, steps=30, drift_tol=0.2):
        if not multi.get("multi"):
            raise ValueError("adaptive mode needs a multi-resolution plan (planner.py with one inventory per res)")
        self.m, self.adapt_steps, self.alpha = multi, adapt_steps, alpha
        self.steps_per_prompt, self.drift_tol = steps, drift_tol
        self.xfer = {}                      # group -> EMA transfer ms (link property: kept across resolutions)
        self.ms = {}                        # group -> EMA compute ms (reset on resolution change)
        self.res, self.plan, self.steps, self.drift_checked = None, None, 0, False
        self.stats = dict(replans=0, lookahead_updates=0, rebuilds=0, kept_resident=0, plan_s=0.0)

    # ------------------------------------------------------------ resolution-level planning
    def _inventory(self, res):
        rm = self.m["res_model"]
        p = self.m["by_res"].get(str(res))
        if p and "infeasible" not in p:     # measured resolution: use its own inventory numbers
            inv = dict(model=rm["model"], res=res, order=p["order"], resident_glue_gb=p["resident_glue_gb"],
                       components_gb=rm["components_gb"], den_workspace_gb=p["workspace_gb"],
                       groups={n: dict(v) for n, v in p["groups"].items()})
        else:
            inv = inventory_at(rm, res)
        for n, v in inv["groups"].items():  # measured link beats the benchmark
            if n in self.xfer:
                v["xfer_ms"] = self.xfer[n]
        return inv

    def _drift(self):
        if not self.plan or not self.xfer:
            return 0.0
        link, g = self.plan["link"], self.plan["groups"]
        r = [self.xfer[n] / xfer_ms(g[n], link) for n in self.xfer if n in g]
        return abs(sum(r) / len(r) - 1) if r else 0.0

    def needs_replan(self, res):
        if res != self.res:
            return True
        if not self.drift_checked and self.steps >= self.adapt_steps:
            self.drift_checked = True
            return self._drift() > self.drift_tol
        return False

    def plan_for(self, res, current_resident=None):
        """Plan for `res`. Keeps `current_resident` if it is close enough to the fresh plan (no weight moves)."""
        t0 = time.perf_counter()
        m, inv = self.m, self._inventory(res)
        args = (m["pcie"], m["vram_gb"], m["host_gb"], m["headroom_gb"])
        fresh = full_plan(inv, *args)             # raises Infeasible
        out = fresh
        if current_resident is not None and set(fresh["resident"]) != set(current_resident):
            try:
                keep = finish_plan(context(inv, *args), inv, set(current_resident), *args[1:])
                gain_ms = (keep["predicted_step_ms"] - fresh["predicted_step_ms"]) * self.steps_per_prompt
                moved = set(fresh["resident"]) ^ set(current_resident)
                link = m["pcie"].get("pageable_busy", fresh["link"])
                move_ms = sum(inv["groups"][n]["bytes"] for n in moved) / (link["bw_GBps"] * 1024 ** 3) * 1e3
                if gain_ms <= move_ms:
                    out = keep
                    self.stats["kept_resident"] += 1
            except Infeasible:
                pass                               # bigger workspace no longer fits: must change residency
        self.stats["replans"] += 1
        self.stats["plan_s"] += time.perf_counter() - t0
        return out

    # ------------------------------------------------------------ step-level adaptation
    def start(self, plan, ex, res):
        """Attach to an executor after a (re-)plan for resolution `res`."""
        if res != self.res:
            self.ms = {}
        self.res, self.plan, self.steps = res, plan, 0
        ex.lookahead = plan["lookahead"] or None
        ex.samples = []
        ex.measure = self.adapt_steps > 0 and bool(plan["lookahead"])
        ex.on_forward = self._on_forward if ex.measure else None

    def _on_forward(self, ex):
        a = self.alpha
        for kind, n, ms in ex.harvest():
            d = self.ms if kind == "exec" else self.xfer
            d[n] = ms if n not in d else (1 - a) * d[n] + a * ms
        self.steps += 1
        if self.steps >= 2 and (self.ms or self.xfer):   # step 1 has no finished events yet
            t0 = time.perf_counter()
            p = self.plan
            g = {}
            for n, v in p["groups"].items():
                g[n] = dict(bytes=v["bytes"], ms=self.ms.get(n, v["ms"]))
                if n in self.xfer:
                    g[n]["xfer_ms"] = self.xfer[n]
            la = choose_lookahead(p["order"], g, set(p["resident"]), ex.window, p["link"])
            ex.lookahead = la or None
            self.stats["lookahead_updates"] += 1
            self.stats["plan_s"] += time.perf_counter() - t0
        if self.steps >= self.adapt_steps:
            ex.measure, ex.on_forward, ex.samples = False, None, []
