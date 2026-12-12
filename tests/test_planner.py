"""CPU unit tests for the planner, the runtime adapter and the overlap analysis (no torch, no GPU).
python -m unittest discover -s tests -v"""
import json, os, random, sqlite3, sys, tempfile, unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from planner import (GB, Infeasible, choose_lookahead, inventory_at, plan, plan_multi, simulate)  # noqa: E402
from adaptive import Adapter  # noqa: E402
import overlap  # noqa: E402

PCIE = {"pinned_busy": {"bw_GBps": 20.0, "lat_ms": 0.05}, "pageable_busy": {"bw_GBps": 8.0, "lat_ms": 0.1}}


def inv(res=1024, n=40, ws_gb=1.5, te_gb=0.5):
    s = (res / 1024) ** 2
    groups = {f"b{i}": dict(bytes=int(random.Random(i).uniform(0.1, 0.3) * GB),
                            ms=random.Random(i + 99).uniform(2, 12) * s) for i in range(n)}
    return dict(model="x", res=res, order=list(groups), resident_glue_gb=0.5,
                components_gb={"text_encoder_0": te_gb}, den_workspace_gb=ws_gb * s, groups=groups)


def vram_used(p, i, headroom=1.0):
    res_b = sum(i["groups"][n]["bytes"] for n in p["resident"])
    return (i["resident_glue_gb"] + i["den_workspace_gb"] + headroom) * GB + res_b + p["window_bytes"]


class PlannerBudget(unittest.TestCase):
    def test_vram_budget_never_exceeded(self):
        for vram in (4, 5, 6, 8, 10, 12):
            i = inv()
            p = plan(i, PCIE, vram, 48)
            self.assertLessEqual(vram_used(p, i), vram * GB + 1, f"budget {vram}")

    def test_everything_fits_is_resident_without_stall(self):
        i = inv()
        p = plan(i, PCIE, 64, 48)
        self.assertEqual(p["window_bytes"], 0)
        self.assertEqual(sorted(p["resident"]), sorted(i["groups"]))
        self.assertAlmostEqual(p["predicted_step_ms"], p["compute_step_ms"], places=6)

    def test_infeasible_budget_raises(self):
        with self.assertRaises(Infeasible):
            plan(inv(), PCIE, 2, 48)

    def test_host_budget_forces_pageable(self):
        self.assertTrue(plan(inv(), PCIE, 6, 48)["pin"])
        p = plan(inv(), PCIE, 6, 0)
        self.assertFalse(p["pin"])
        self.assertEqual(p["link"]["bw_GBps"], PCIE["pageable_busy"]["bw_GBps"])

    def test_more_vram_is_never_slower(self):
        steps = [plan(inv(), PCIE, v, 48)["predicted_step_ms"] for v in (4, 5, 6, 8, 12)]
        for a, b in zip(steps, steps[1:]):
            self.assertLessEqual(b, a + 1e-6)


class Ablations(unittest.TestCase):
    def test_no_residency_streams_everything_and_is_not_faster(self):
        i = inv()
        full, nores = plan(i, PCIE, 6, 48), plan(i, PCIE, 6, 48, residency=False)
        self.assertEqual(nores["resident"], [])
        self.assertFalse(nores["residency_selection"])
        self.assertLessEqual(vram_used(nores, i), 6 * GB + 1)
        self.assertGreaterEqual(nores["predicted_step_ms"], full["predicted_step_ms"] - 1e-6)

    def test_no_workspace_spends_the_reserve_on_weights(self):
        i = inv(res=1280)
        p, nows = plan(i, PCIE, 6, 48), plan(i, PCIE, 6, 48, reserve_workspace=False)
        self.assertFalse(nows["reserve_workspace"])
        res_b = lambda q: sum(i["groups"][n]["bytes"] for n in q["resident"]) + q["window_bytes"]
        reserve = (i["den_workspace_gb"] + 1.0) * GB          # workspace(res) + headroom
        self.assertAlmostEqual(res_b(nows) - res_b(p), reserve, delta=1024)
        self.assertGreater(vram_used(nows, i), 6 * GB)        # real peak would exceed the budget: expect OOM


class Lookahead(unittest.TestCase):
    def test_depth_matches_fill_and_is_bounded(self):
        for vram in (5, 6, 8):
            p = plan(inv(), PCIE, vram, 48)
            self.assertLessEqual(p["predicted_step_ms"], p["predicted_step_ms_fill"] * 1.001 + 1e-6, f"budget {vram}")
            m = len(set(p["order"]) - set(p["resident"]))
            self.assertTrue(all(1 <= d <= m - 1 for d in p["lookahead"].values()))

    def test_fast_link_needs_only_shallow_prefetch(self):
        fast = {k: dict(v, bw_GBps=v["bw_GBps"] * 100) for k, v in PCIE.items()}
        p = plan(inv(), fast, 6, 48)
        self.assertAlmostEqual(p["predicted_stall_ms"], 0, delta=0.5)
        self.assertLessEqual(p["max_lookahead"], 2)

    def test_simulate_lookahead_one_is_not_faster_than_fill(self):
        i = inv(); p = plan(i, PCIE, 6, 48); r = set(p["resident"])
        one = {n: 1 for n in i["groups"] if n not in r}
        s1 = simulate(i["order"], i["groups"], r, p["window_bytes"], p["link"], one)[0]
        sf = simulate(i["order"], i["groups"], r, p["window_bytes"], p["link"])[0]
        self.assertGreaterEqual(s1, sf - 1e-6)

    def test_measured_xfer_overrides_benchmark(self):
        i = inv(); p = plan(i, PCIE, 6, 48); r = set(p["resident"])
        g = {n: dict(v, xfer_ms=0.001) for n, v in i["groups"].items()}
        la = choose_lookahead(i["order"], g, r, p["window_bytes"], p["link"])
        self.assertEqual(max(la.values()), 1)          # free transfers: prefetching one ahead is enough


class MultiResolution(unittest.TestCase):
    def test_linear_fit_recovers_inventory(self):
        m = plan_multi([inv(768), inv(1024), inv(1280)], PCIE, 6, 48)
        got, want = inventory_at(m["res_model"], 1024), inv(1024)
        self.assertAlmostEqual(got["den_workspace_gb"], want["den_workspace_gb"], places=6)
        for n in want["groups"]:
            self.assertAlmostEqual(got["groups"][n]["ms"], want["groups"][n]["ms"], places=6)

    def test_plan_is_json_serialisable(self):
        json.dumps(plan_multi([inv(768), inv(1024)], PCIE, 6, 48))


class FakeExecutor:
    def __init__(self, window):
        self.window, self.lookahead, self.samples, self.measure, self.on_forward, self.fake = window, None, [], False, None, []

    def harvest(self):
        out, self.fake = self.fake, []
        return out


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.m = json.loads(json.dumps(plan_multi([inv(768), inv(1024), inv(1280)], PCIE, 6, 48)))

    def test_unseen_resolution_and_infeasible(self):
        ad = Adapter(self.m)
        p = ad.plan_for(896)
        self.assertEqual(p["res"], 896)
        with self.assertRaises(Infeasible):
            ad.plan_for(4096)

    def test_ema_replans_lookahead_then_stops_measuring(self):
        ad = Adapter(self.m, adapt_steps=3)
        p = ad.plan_for(1024); ex = FakeExecutor(p["window_bytes"]); ad.start(p, ex, 1024)
        self.assertTrue(ex.measure)
        streamed = [n for n in p["groups"] if n not in set(p["resident"])]
        for _ in range(3):
            ex.fake = [("xfer", n, 0.001) for n in streamed] + [("exec", n, v["ms"]) for n, v in p["groups"].items()]
            ex.on_forward(ex)
        self.assertEqual(ad.stats["lookahead_updates"], 2)
        self.assertFalse(ex.measure)
        self.assertEqual(max(ex.lookahead.values()), 1)  # measured link is ~free -> shallow prefetch

    def test_drift_triggers_residency_replan(self):
        ad = Adapter(self.m, adapt_steps=1)
        p = ad.plan_for(1024); ex = FakeExecutor(p["window_bytes"]); ad.start(p, ex, 1024)
        self.assertFalse(ad.needs_replan(1024))
        ad.xfer = {n: 10 * v["bytes"] / (20 * GB) * 1e3 for n, v in p["groups"].items()}   # link 10x slower
        ad.steps = 1
        self.assertTrue(ad.needs_replan(1024))
        self.assertTrue(ad.needs_replan(1280))


class OverlapTests(unittest.TestCase):
    def test_interval_math_and_nvtx_clipping(self):
        ms = 1_000_000
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x_planned_1024_12.sqlite")
            db = sqlite3.connect(path)
            db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start,end,bytes,copyKind)")
            db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end)")
            db.execute("CREATE TABLE NVTX_EVENTS(start,end,text,textId)")
            db.execute("CREATE TABLE StringIds(id,value)")
            db.executemany("INSERT INTO NVTX_EVENTS VALUES(?,?,?,?)",
                           [(0, 100 * ms, None, 1), (200 * ms, 300 * ms, "prompt1", None)])
            db.execute("INSERT INTO StringIds VALUES(1,'prompt0')")
            db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES(?,?,?,?)",
                           [(10 * ms, 30 * ms, GB, 1), (50 * ms, 70 * ms, GB, 1), (150 * ms, 160 * ms, GB, 1),
                            (210 * ms, 230 * ms, GB, 1), (0, 90 * ms, 5, 2)])
            db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(?,?)",
                           [(0, 40 * ms), (20 * ms, 60 * ms), (240 * ms, 250 * ms)])
            db.commit(); db.close()
            r = overlap.analyse(path)
        self.assertEqual(r["images"], 2)
        self.assertAlmostEqual(r["h2d_ms"], 30.0)        # (20 + 20 + 20) / 2, the copy outside the prompts is ignored
        self.assertAlmostEqual(r["overlap_ms"], 15.0)
        self.assertAlmostEqual(r["overlap_pct"], 50.0)
        self.assertAlmostEqual(r["h2d_gb"], 1.5)


if __name__ == "__main__":
    unittest.main()
