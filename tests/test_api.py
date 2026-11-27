import unittest

try:
    from fastapi.testclient import TestClient
    HAVE = True
except Exception:  # noqa: BLE001
    HAVE = False


@unittest.skipUnless(HAVE, "fastapi not installed")
class TestAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from capfc.api import create_app
        from capfc.data import generate
        from capfc.pipeline import build_bundle
        from capfc.service import ForecastService
        cls.c = TestClient(create_app(ForecastService(build_bundle(generate(40, 36, seed=5), trees=5))))

    body = {"target": "cpu", "items": [{"ts": "2026-02-10T14:00:00", "tier": "serving", "region": "us",
                                        "n_shards": 20, "replicas": 3, "fanout": 6, "history": [30.0] * 48}]}

    def test_health_metrics(self):
        self.assertEqual(self.c.get("/health").json()["status"], "ok")
        self.assertIn("capfc_requests_total", self.c.get("/metrics").text)

    def test_forecast(self):
        r = self.c.post("/v1/forecast", json=self.body)
        self.assertEqual(r.status_code, 200)
        f = r.json()["forecasts"][0]
        self.assertLessEqual(f["p90"], f["p99"])
        self.assertIn("x-request-id", r.headers)

    def test_bad_input_422(self):
        b = {**self.body, "items": [{**self.body["items"][0], "tier": "gpu"}]}
        self.assertEqual(self.c.post("/v1/forecast", json=b).status_code, 422)

    def test_feedback_dedup(self):
        fb = {"event_id": "a", "target": "cpu", "actual": 5, "p90": 6, "p99": 9}
        self.c.post("/v1/feedback", json=fb)
        self.assertFalse(self.c.post("/v1/feedback", json=fb).json()["accepted"])
