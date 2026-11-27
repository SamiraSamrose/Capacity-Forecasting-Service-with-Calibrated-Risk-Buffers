import numpy as np
from sklearn.ensemble import RandomForestRegressor
from .calibration import LogResidualCalibrator
from .constants import LEVELS
from .features import GROUPS


RANGE_COLS = {"log_shards", "fanout", "replicas", "hist_mean_log", "lag_h_log"}


class CapacityModel:
    """Random Forest on log(demand) + conformal p90/p99 buffers."""

    def __init__(self, groups=("temporal", "topology", "history"), log_target=True,
                 n_estimators=40, min_samples_leaf=20, max_samples=0.25,
                 max_features=0.5, seed=0):
        self.groups, self.log_target = tuple(groups), log_target
        self.cols = [c for g in self.groups for c in GROUPS[g]]
        self.rf = RandomForestRegressor(
            n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
            max_samples=max_samples, max_features=max_features, n_jobs=-1, random_state=seed)

    def fit(self, X, y):
        y = np.asarray(y, float)
        self.rf.fit(X[self.cols].values, np.log(y) if self.log_target else y)
        chk = [c for c in self.cols if c in RANGE_COLS]
        self.range_ = {c: (float(X[c].min()), float(X[c].max())) for c in chk}
        return self

    def out_of_range(self, X):
        """True where any scale-like feature lies outside the training range (RF cannot extrapolate)."""
        bad = np.zeros(len(X), dtype=bool)
        for c, (lo, hi) in self.range_.items():
            bad |= (X[c].values < lo - 1e-6) | (X[c].values > hi + 1e-6)
        return bad

    def predict(self, X):
        p = self.rf.predict(X[self.cols].values)
        return np.exp(p) if self.log_target else np.maximum(p, 1e-6)

    def calibrate(self, X, y, group, levels=LEVELS, mondrian=True):
        self.calibrator = LogResidualCalibrator(levels, mondrian=mondrian).fit(self.predict(X), y, group)
        return self

    def predict_interval(self, X, group):
        p = self.predict(X)
        return p, {l: self.calibrator.upper(p, group, l) for l in self.calibrator.levels}
