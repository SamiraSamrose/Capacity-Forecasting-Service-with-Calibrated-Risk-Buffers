"""Resilient HTTP client for the forecasting API (stdlib only).

Timeout 3 s by default (configurable 2-5 s), up to 3 retries with exponential backoff and full jitter
(100 ms base, 2 s cap), retries limited to a budget of 10% of traffic (plus a small floor so a cold
client can still retry). Only transport errors and 502/503/504 are retried; 4xx are never retried.
All endpoints are idempotent (feedback is de-duplicated on event_id), so retries are safe.
"""
import json
import random
import socket
import time
import urllib.error
import urllib.request
import uuid

RETRY_STATUS = {502, 503, 504}


class CapfcError(Exception):
    pass


class CapfcHTTPError(CapfcError):
    def __init__(self, status, body):
        super().__init__(f"HTTP {status}: {body}")
        self.status, self.body = status, body


class CapfcClient:
    def __init__(self, base_url, timeout=3.0, max_retries=3, backoff_base=0.1, backoff_cap=2.0,
                 retry_budget=0.10, min_retry_allowance=10, sleep=time.sleep, rng=None):
        self.base_url = base_url.rstrip("/")
        self.timeout, self.max_retries = timeout, max_retries
        self.backoff_base, self.backoff_cap = backoff_base, backoff_cap
        self.retry_budget, self.min_retry_allowance = retry_budget, min_retry_allowance
        self._sleep, self._rng = sleep, rng or random.Random()
        self.requests = 0
        self.retries = 0

    def _retry_allowed(self, attempt):
        within_budget = self.retries < self.min_retry_allowance + self.retry_budget * self.requests
        return attempt < self.max_retries and within_budget

    def _delay(self, attempt):
        return self._rng.uniform(0, min(self.backoff_cap, self.backoff_base * (2 ** attempt)))

    def _request(self, method, path, body=None):
        self.requests += 1
        data = json.dumps(body).encode() if body is not None else None
        headers = {"content-type": "application/json", "x-request-id": uuid.uuid4().hex[:12]}
        attempt = 0
        while True:
            req = urllib.request.Request(self.base_url + path, data=data, method=method, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read().decode() or "null")
            except urllib.error.HTTPError as e:
                if e.code in RETRY_STATUS and self._retry_allowed(attempt):
                    err = None
                else:
                    raise CapfcHTTPError(e.code, e.read().decode(errors="replace")) from e
            except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as e:
                if not self._retry_allowed(attempt):
                    raise CapfcError(f"request failed after {attempt + 1} attempt(s): {e}") from e
            self.retries += 1
            self._sleep(self._delay(attempt))
            attempt += 1

    def health(self):
        return self._request("GET", "/health")

    def forecast(self, target, items):
        return self._request("POST", "/v1/forecast", {"target": target, "items": items})

    def plan(self, target, items):
        return self._request("POST", "/v1/plan", {"target": target, "items": items})

    def feedback(self, target, actual, p90, p99, event_id=None):
        return self._request("POST", "/v1/feedback", {
            "event_id": event_id or uuid.uuid4().hex, "target": target,
            "actual": actual, "p90": p90, "p99": p99})
