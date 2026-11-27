import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pandas as pd

from capfc.client import CapfcClient, CapfcError, CapfcHTTPError
from capfc.config import Settings
from capfc.data import generate
from capfc.ingest import assert_dense, ensure_dense, load_raw
from capfc.pipeline import evaluate_gate


class _Stub(BaseHTTPRequestHandler):
    script = []  # list of status codes, consumed in order
    calls = 0

    def _do(self):
        type(self).calls += 1
        code = type(self).script.pop(0) if type(self).script else 200
        body = json.dumps({"ok": code == 200}).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = do_POST = _do

    def log_message(self, *a):
        pass


class TestClient(unittest.TestCase):
    def setUp(self):
        self.srv = HTTPServer(("127.0.0.1", 0), _Stub)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_port}"
        _Stub.calls = 0

    def tearDown(self):
        self.srv.shutdown()

    def test_retries_then_succeeds(self):
        _Stub.script = [503, 503, 200]
        c = CapfcClient(self.url, sleep=lambda s: None)
        self.assertTrue(c.health()["ok"])
        self.assertEqual((_Stub.calls, c.retries), (3, 2))

    def test_gives_up_after_max_retries(self):
        _Stub.script = [503] * 10
        c = CapfcClient(self.url, sleep=lambda s: None)
        with self.assertRaises(CapfcHTTPError) as cm:
            c.health()
        self.assertEqual((cm.exception.status, _Stub.calls), (503, 4))  # 1 try + 3 retries

    def test_no_retry_on_4xx(self):
        _Stub.script = [422]
        c = CapfcClient(self.url, sleep=lambda s: None)
        with self.assertRaises(CapfcHTTPError):
            c.forecast("cpu", [])
        self.assertEqual(_Stub.calls, 1)

    def test_retry_budget_caps_retries(self):
        c = CapfcClient(self.url, sleep=lambda s: None, min_retry_allowance=1, retry_budget=0.0)
        _Stub.script = [503, 503, 503]
        with self.assertRaises(CapfcHTTPError):
            c.health()
        self.assertEqual(c.retries, 1)

    def test_connection_refused_raises(self):
        c = CapfcClient("http://127.0.0.1:9", timeout=0.5, max_retries=1, sleep=lambda s: None)
        with self.assertRaises(CapfcError):
            c.health()

    def test_backoff_bounded(self):
        c = CapfcClient(self.url)
        for a in range(6):
            self.assertLessEqual(c._delay(a), c.backoff_cap)


class TestIngest(unittest.TestCase):
    def _small(self):
        return generate(6, 3, seed=1)

    def test_assert_dense_ok_and_gap(self):
        df = self._small()
        assert_dense(df)
        with self.assertRaises(ValueError):
            assert_dense(df.drop(index=10).reset_index(drop=True))

    def test_ensure_dense_fills_small_gap_and_drops_large(self):
        df = self._small()
        small = df.drop(index=[10, 11]).reset_index(drop=True)          # 2h gap in entity 0
        large = small.drop(index=range(100, 110)).reset_index(drop=True)  # 10h gap in entity 1 (rows 72..143)
        out = ensure_dense(small)
        self.assertEqual(out["entity_id"].nunique(), 6)
        self.assertTrue(np.isfinite(out["cpu_cores"]).all())
        assert_dense(out)
        out2 = ensure_dense(large)
        self.assertLess(out2["entity_id"].nunique(), 6)

    def test_schema_errors(self):
        with self.assertRaises(ValueError):
            ensure_dense(self._small().drop(columns=["tier"]))
        bad = self._small()
        bad["tier"] = "gpu"
        with self.assertRaises(ValueError):
            ensure_dense(bad)

    def test_unknown_and_unconfigured_sources(self):
        with self.assertRaises(ValueError):
            load_raw("ftp://nope")
        with self.assertRaises(ValueError):
            load_raw("bigquery")  # no table configured (raised before any network use)


class TestGateAndConfig(unittest.TestCase):
    def _t(self, gain, c90, c99):
        return {"cpu": {"headline": {"mdape_reduction_vs_last_run": gain}, "full": {"cov_p90": c90, "cov_p99": c99}}}

    def test_gate(self):
        self.assertEqual(evaluate_gate(self._t(0.24, 0.895, 0.99)), [])
        self.assertEqual(len(evaluate_gate(self._t(0.02, 0.895, 0.99))), 1)
        self.assertEqual(len(evaluate_gate(self._t(0.24, 0.80, 0.90))), 2)

    def test_settings_env(self):
        import os
        os.environ["REQUEST_TIMEOUT_S"] = "2.5"
        os.environ["MONITOR_WINDOW"] = "100"
        try:
            s = Settings.from_env()
            self.assertEqual((s.request_timeout_s, s.monitor_window), (2.5, 100))
            os.environ["PORT"] = "abc"
            with self.assertRaises(ValueError):
                Settings.from_env()
        finally:
            for k in ("REQUEST_TIMEOUT_S", "MONITOR_WINDOW", "PORT"):
                os.environ.pop(k, None)


if __name__ == "__main__":
    unittest.main()
