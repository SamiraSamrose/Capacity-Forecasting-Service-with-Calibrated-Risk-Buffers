"""Framework-free serving core (wrapped by api.py). Testable and fault-injectable without FastAPI."""
import logging
import math
import threading
from collections import OrderedDict, deque

import joblib
import numpy as np
import pandas as pd

from .config import Settings
from .constants import REGIONS, TARGETS, TIERS
from .features import MIN_PERIODS, design_matrix

log = logging.getLogger("capfc.service")


class CoverageMonitor:
    """Rolling empirical coverage from /feedback (actuals arriving after the fact)."""

    def __init__(self, window=500, min_obs=50, alarm_p90=0.80, alarm_p99=0.95, dedup=10000):
        self.w = {t: deque(maxlen=window) for t in TARGETS}
        self.min_obs, self.alarm_p90, self.alarm_p99 = min_obs, alarm_p90, alarm_p99
        self.seen = OrderedDict()
        self.dedup = dedup
        self._lock = threading.Lock()

    def add(self, event_id, target, actual, p90, p99):
        with self._lock:
            if event_id in self.seen:
                return False  # duplicate delivery: idempotent no-op
            self.seen[event_id] = 1
            if len(self.seen) > self.dedup:
                self.seen.popitem(last=False)
            self.w[target].append((actual <= p90, actual <= p99))
            return True

    def stats(self, target):
        with self._lock:
            w = list(self.w[target])
        n = len(w)
        if n == 0:
            return {"n": 0, "cov90": None, "cov99": None, "alarm": False}
        c90, c99 = sum(a for a, _ in w) / n, sum(b for _, b in w) / n
        alarm = n >= self.min_obs and (c90 < self.alarm_p90 or c99 < self.alarm_p99)
        return {"n": n, "cov90": c90, "cov99": c99, "alarm": alarm}


class ForecastService:
    def __init__(self, bundle, version="dev", settings=None):
        cfg = settings or Settings.from_env()
        self.bundle, self.version = bundle, version
        self.horizon = bundle["horizon"]
        self.plan_draws = cfg.plan_draws
        self.monitor = CoverageMonitor(window=cfg.monitor_window, min_obs=cfg.monitor_min_obs,
                                       alarm_p90=cfg.monitor_alarm_p90, alarm_p99=cfg.monitor_alarm_p99,
                                       dedup=cfg.monitor_dedup)

    @classmethod
    def load(cls, path, prev_path=None, settings=None):
        """Load model; fall back to last-known-good if the primary artifact is corrupt."""
        for p, tag in ((path, "current"), (prev_path, "previous")):
            if not p:
                continue
            try:
                b = joblib.load(p)
                log.info("model loaded", extra={"ctx": {"path": str(p), "slot": tag}})
                return cls(b, version=f"{tag}:{p}", settings=settings)
            except Exception as e:  # noqa: BLE001
                log.error("model load failed", extra={"ctx": {"path": str(p), "err": repr(e)}})
        raise RuntimeError("no loadable model artifact")

    # ---------- validation ----------
    @staticmethod
    def validate(it):
        if it.get("tier") not in TIERS:
            raise ValueError(f"tier must be one of {TIERS}")
        if it.get("region") not in REGIONS:
            raise ValueError(f"region must be one of {REGIONS}")
        for k in ("n_shards", "replicas", "fanout"):
            v = it.get(k)
            if not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
                raise ValueError(f"{k} must be a positive finite number")
        pd.Timestamp(it["ts"])  # raises on garbage
        h = it.get("history")
        if h is not None:
            a = np.asarray(h, float)
            if not np.all(np.isfinite(a)) or np.any(a <= 0):
                raise ValueError("history must be finite and > 0")

    def _frame(self, items):
        rows = []
        for it in items:
            h = it.get("history")
            ok = h is not None and len(h) >= MIN_PERIODS
            lh = np.log(np.asarray(h, float)) if ok else None
            rows.append({
                "ts": pd.Timestamp(it["ts"]), "tier": it["tier"], "region": it["region"],
                "n_shards": it["n_shards"], "replicas": it["replicas"], "fanout": it["fanout"],
                "lag_h_log": lh[-1] if ok else np.nan,
                "hist_mean_log": lh.mean() if ok else np.nan,
                "hist_std_log": lh.std(ddof=1) if ok else np.nan,
                "_has_hist": ok,
            })
        return pd.DataFrame(rows)

    def forecast(self, target, items):
        for it in items:
            self.validate(it)
        df = self._frame(items)
        X = design_matrix(df)
        out = [None] * len(df)
        for name, mask in (("primary", df["_has_hist"].values), ("fallback", ~df["_has_hist"].values)):
            if not mask.any():
                continue
            m = self.bundle["targets"][target][name]
            p, up = m.predict_interval(X[mask], df.loc[mask, "tier"].values)
            oor = m.out_of_range(X[mask])
            for j, i in enumerate(np.where(mask)[0]):
                out[i] = {"point": float(p[j]), "p90": float(up[0.9][j]), "p99": float(up[0.99][j]),
                          "model": name, "out_of_range": bool(oor[j])}
        return out

    def plan(self, target, items, n_draws=None, seed=0):
        """Fleet-level capacity: sum of point forecasts, Monte-Carlo quantiles, and the
        conservative sum-of-p99. MC assumes independent residuals (see docs: failure modes)."""
        n_draws = n_draws or self.plan_draws
        fc = self.forecast(target, items)
        df = self._frame(items)
        rng = np.random.default_rng(seed)
        totals = np.zeros(n_draws)
        for name in ("primary", "fallback"):
            idx = [i for i, f in enumerate(fc) if f["model"] == name]
            if not idx:
                continue
            cal = self.bundle["targets"][target][name].calibrator
            pts = np.array([fc[i]["point"] for i in idx])
            res = cal.draw(df.loc[idx, "tier"].values, n_draws, rng)
            totals += (pts[:, None] * np.exp(res)).sum(axis=0)
        return {
            "n_entities": len(items),
            "sum_point": float(sum(f["point"] for f in fc)),
            "mc_p50": float(np.quantile(totals, 0.5)),
            "mc_p90": float(np.quantile(totals, 0.9)),
            "mc_p99": float(np.quantile(totals, 0.99)),
            "sum_of_p99_conservative": float(sum(f["p99"] for f in fc)),
            "assumption": "independent per-entity residuals; correlated load shocks make mc_p99 optimistic",
        }

    def feedback(self, event_id, target, actual, p90, p99):
        if not (math.isfinite(actual) and actual > 0):
            raise ValueError("actual must be finite and > 0")
        fresh = self.monitor.add(event_id, target, actual, p90, p99)
        return {"accepted": fresh, **self.monitor.stats(target)}
