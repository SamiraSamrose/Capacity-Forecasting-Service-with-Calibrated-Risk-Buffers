"""Split-conformal upper buffers on log-ratio residuals, optionally Mondrian (per group)."""
import math
import numpy as np
from .constants import LEVELS


def conformal_quantile(r, level):
    r = np.sort(np.asarray(r, dtype=float))
    n = len(r)
    k = min(n, math.ceil((n + 1) * level))
    return float(r[k - 1])


class LogResidualCalibrator:
    def __init__(self, levels=LEVELS, min_group=200, mondrian=True, max_samples=5000, seed=0):
        self.levels, self.min_group, self.mondrian = tuple(levels), min_group, mondrian
        self.max_samples, self.seed = max_samples, seed

    def _sub(self, r, rng):
        return r if len(r) <= self.max_samples else rng.choice(r, self.max_samples, replace=False)

    def fit(self, pred, y, group):
        pred, y, group = np.asarray(pred, float), np.asarray(y, float), np.asarray(group)
        r = np.log(y) - np.log(np.maximum(pred, 1e-9))
        rng = np.random.default_rng(self.seed)
        self.global_q = {l: conformal_quantile(r, l) for l in self.levels}
        self.group_q, self.samples = {}, {"__all__": self._sub(r, rng)}
        self.n_cal = len(r)
        if self.mondrian:
            for g in np.unique(group):
                m = group == g
                if m.sum() >= self.min_group:
                    self.group_q[g] = {l: conformal_quantile(r[m], l) for l in self.levels}
                    self.samples[g] = self._sub(r[m], rng)
        return self

    def q(self, group, level):
        group = np.atleast_1d(group)
        uniq, inv = np.unique(group, return_inverse=True)
        qs = np.array([self.group_q.get(g, self.global_q)[level] for g in uniq])
        return qs[inv]

    def upper(self, pred, group, level):
        return np.asarray(pred, float) * np.exp(self.q(group, level))

    def draw(self, group, n, rng):
        """n residual draws (len(group) x n) from each entity's group distribution."""
        group = np.atleast_1d(group)
        out = np.empty((len(group), n))
        for g in np.unique(group):
            m = group == g
            s = self.samples.get(g, self.samples["__all__"])
            out[m] = s[rng.integers(0, len(s), (int(m.sum()), n))]
        return out
