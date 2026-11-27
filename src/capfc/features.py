"""Leakage-safe feature engineering.

History features at row t only use observations at or before t - horizon
(the forecast origin). The same `design_matrix` is used in training and
serving so there is no train/serve skew.
"""
import numpy as np
import pandas as pd
from .constants import TIERS, REGIONS

TEMPORAL = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend"]
TOPOLOGY = (["log_shards", "replicas", "fanout"]
            + [f"tier_{t}" for t in TIERS] + [f"region_{r}" for r in REGIONS])
HISTORY = ["hist_mean_log", "hist_std_log", "lag_h_log"]
GROUPS = {"temporal": TEMPORAL, "topology": TOPOLOGY, "history": HISTORY}
WINDOW = 168
MIN_PERIODS = 24


def add_history(df: pd.DataFrame, target_col: str, horizon: int) -> pd.DataFrame:
    """df must be sorted by (entity_id, ts) on a dense hourly grid."""
    out = df.copy()
    ly = np.log(out[target_col])
    by = out["entity_id"]
    lag = ly.groupby(by, sort=False).shift(horizon)
    out["lag_h_log"] = lag
    roll = lag.groupby(by, sort=False)
    out["hist_mean_log"] = roll.transform(lambda s: s.rolling(WINDOW, min_periods=MIN_PERIODS).mean())
    out["hist_std_log"] = roll.transform(lambda s: s.rolling(WINDOW, min_periods=MIN_PERIODS).std())
    out["lag_168"] = out.groupby("entity_id", sort=False)[target_col].shift(168)
    return out


def design_matrix(df: pd.DataFrame, groups=("temporal", "topology", "history")) -> pd.DataFrame:
    ts = pd.to_datetime(df["ts"])
    X = pd.DataFrame(index=df.index)
    h, d = ts.dt.hour.values, ts.dt.dayofweek.values
    X["hour_sin"] = np.sin(2 * np.pi * h / 24)
    X["hour_cos"] = np.cos(2 * np.pi * h / 24)
    X["dow_sin"] = np.sin(2 * np.pi * d / 7)
    X["dow_cos"] = np.cos(2 * np.pi * d / 7)
    X["is_weekend"] = (d >= 5).astype(float)
    X["log_shards"] = np.log(df["n_shards"].astype(float))
    X["replicas"] = df["replicas"].astype(float)
    X["fanout"] = df["fanout"].astype(float)
    for t in TIERS:
        X[f"tier_{t}"] = (df["tier"] == t).astype(float)
    for r in REGIONS:
        X[f"region_{r}"] = (df["region"] == r).astype(float)
    for c in HISTORY:
        X[c] = df[c].astype(float) if c in df else np.nan
    cols = [c for g in groups for c in GROUPS[g]]
    return X[cols].astype("float32")
