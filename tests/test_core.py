import unittest

import numpy as np

from capfc.calibration import LogResidualCalibrator, conformal_quantile
from capfc.data import generate
from capfc.features import add_history, design_matrix
from capfc.metrics import coverage, mdape
from capfc.pipeline import build_bundle, prepare
from capfc.service import ForecastService


class TestData(unittest.TestCase):
    def test_shape_and_positive(self):
        df = generate(20, 12, seed=1)
        self.assertEqual(len(df), 20 * 12 * 24)
        self.assertTrue((df.cpu_cores > 0).all() and (df.mem_gb > 0).all())

    def test_deterministic(self):
        a, b = generate(10, 10, seed=3), generate(10, 10, seed=3)
        self.assertTrue(a.equals(b))


class TestFeatures(unittest.TestCase):
    def test_no_leakage(self):
        df = generate(5, 20, seed=2).sort_values(["entity_id", "ts"]).reset_index(drop=True)
        f = add_history(df, "cpu_cores", horizon=24)
        e0 = f[f.entity_id == 0].reset_index(drop=True)
        t = 400
        ly = np.log(e0["cpu_cores"].values)
        window = ly[max(0, t - 24 - 167): t - 24 + 1]  # ends at the forecast origin t-24
        self.assertAlmostEqual(e0.loc[t, "hist_mean_log"], window.mean(), places=6)
        self.assertAlmostEqual(e0.loc[t, "lag_h_log"], ly[t - 24], places=9)

    def test_design_matrix_columns(self):
        d = prepare(generate(5, 14, seed=2), "cpu", 24, warmup_days=8)
        X = design_matrix(d)
        self.assertFalse(X.isna().any().any())


class TestCalibration(unittest.TestCase):
    def test_conformal_coverage_iid(self):
        rng = np.random.default_rng(0)
        pred = np.full(60000, 10.0)
        y = pred * np.exp(rng.normal(0, 0.3, 60000))
        g = np.array(["a"] * 60000)
        cal = LogResidualCalibrator().fit(pred[:30000], y[:30000], g[:30000])
        for l in (0.9, 0.99):
            self.assertAlmostEqual(coverage(y[30000:], cal.upper(pred[30000:], g[30000:], l)), l, delta=0.01)

    def test_quantile_finite_sample(self):
        self.assertEqual(conformal_quantile([1, 2, 3], 0.99), 3)

    def test_metrics(self):
        self.assertAlmostEqual(mdape([10, 10, 10], [11, 9, 20]), 0.1)


class TestService(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.svc = ForecastService(build_bundle(generate(40, 36, seed=5), trees=5))

    def item(self, **kw):
        b = {"ts": "2026-02-10T14:00:00", "tier": "serving", "region": "us", "n_shards": 20,
             "replicas": 3, "fanout": 6, "history": [30.0] * 48}
        b.update(kw)
        return b

    def test_forecast_ordered(self):
        o = self.svc.forecast("cpu", [self.item()])[0]
        self.assertEqual(o["model"], "primary")
        self.assertLessEqual(o["point"], o["p90"])
        self.assertLessEqual(o["p90"], o["p99"])

    def test_out_of_range_flag(self):
        self.assertTrue(self.svc.forecast("cpu", [self.item(n_shards=1e6, history=[1e6] * 48)])[0]["out_of_range"])
        self.assertFalse(self.svc.forecast("cpu", [self.item()])[0]["out_of_range"])

    def test_fallback_without_history(self):
        self.assertEqual(self.svc.forecast("mem", [self.item(history=None)])[0]["model"], "fallback")

    def test_validation(self):
        for bad in ({"tier": "x"}, {"n_shards": 0}, {"history": [-1.0] * 30}):
            with self.assertRaises(ValueError):
                self.svc.forecast("cpu", [self.item(**bad)])

    def test_plan_bounds(self):
        p = self.svc.plan("cpu", [self.item() for _ in range(20)])
        self.assertLessEqual(p["mc_p50"], p["mc_p99"])
        self.assertLessEqual(p["mc_p99"], p["sum_of_p99_conservative"])

    def test_feedback_idempotent_and_alarm(self):
        s = ForecastService(self.svc.bundle)
        for _ in range(3):
            s.feedback("e", "cpu", 1.0, 2.0, 3.0)
        self.assertEqual(s.monitor.stats("cpu")["n"], 1)
        for i in range(100):
            s.feedback(f"x{i}", "cpu", 10.0, 2.0, 3.0)
        self.assertTrue(s.monitor.stats("cpu")["alarm"])


if __name__ == "__main__":
    unittest.main()
