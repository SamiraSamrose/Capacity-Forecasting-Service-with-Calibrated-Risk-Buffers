import pandas as pd
from .constants import TARGET_COL
from .features import add_history, design_matrix
from .ingest import assert_dense
from .model import CapacityModel

WARMUP_DAYS = 8


def prepare(df, target, horizon=24, warmup_days=WARMUP_DAYS):
    """Add history features, drop warm-up rows, return frame sorted by (entity, ts)."""
    col = TARGET_COL[target]
    d = df.sort_values(["entity_id", "ts"]).reset_index(drop=True)
    assert_dense(d)
    d = add_history(d, col, horizon)
    d["day"] = (d["ts"] - d["ts"].min()).dt.days
    d = d[d["day"] >= warmup_days].dropna(subset=["hist_mean_log", "hist_std_log", "lag_h_log"])
    return d.rename(columns={col: "y"}).reset_index(drop=True)


def split(d, train_days=14, cal_days=6, warmup_days=WARMUP_DAYS):
    a, b = warmup_days + train_days, warmup_days + train_days + cal_days
    return d["day"] < a, (d["day"] >= a) & (d["day"] < b), d["day"] >= b


def fit_calibrated(d, X, tr, ca, groups, log_target=True, trees=40, seed=0, mondrian=True):
    m = CapacityModel(groups=groups, log_target=log_target, n_estimators=trees, seed=seed)
    m.fit(X[tr], d.loc[tr, "y"])
    m.calibrate(X[ca], d.loc[ca, "y"], d.loc[ca, "tier"].values, mondrian=mondrian)
    return m


def build_bundle(df, horizon=24, trees=40, train_days=14, cal_days=6, seed=0):
    """Train primary (full features) + fallback (no history) for cpu and mem."""
    bundle = {"horizon": horizon, "targets": {}}
    for target in ("cpu", "mem"):
        d = prepare(df, target, horizon)
        X = design_matrix(d)
        tr, ca, _ = split(d, train_days, cal_days)
        bundle["targets"][target] = {
            "primary": fit_calibrated(d, X, tr, ca, ("temporal", "topology", "history"), True, trees, seed),
            "fallback": fit_calibrated(d, X, tr, ca, ("temporal", "topology"), True, trees, seed),
        }
    return bundle


def evaluate_gate(targets, min_gain=0.05, tol=0.03):
    """Publication gate: returns a list of failure messages (empty list = candidate may be published).

    `targets` is the `targets` block of results.json. Per target the candidate must beat the last-run
    baseline MdAPE by >= min_gain and have held-out p90/p99 coverage within `tol` of nominal.
    """
    failures = []
    for tgt, T in targets.items():
        gain, f = T["headline"]["mdape_reduction_vs_last_run"], T["full"]
        if gain < min_gain:
            failures.append(f"{tgt}: MdAPE gain {gain:.3f} below {min_gain}")
        if abs(f["cov_p90"] - 0.90) > tol:
            failures.append(f"{tgt}: p90 coverage {f['cov_p90']:.3f} outside 0.90 +/- {tol}")
        if abs(f["cov_p99"] - 0.99) > tol:
            failures.append(f"{tgt}: p99 coverage {f['cov_p99']:.3f} outside 0.99 +/- {tol}")
    return failures
