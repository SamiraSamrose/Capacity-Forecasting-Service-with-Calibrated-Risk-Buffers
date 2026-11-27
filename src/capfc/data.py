"""Synthetic fleet generator.

Each row is one (entity, hour) observation of peak CPU cores / memory GB.
Structure deliberately mirrors what makes real capacity data hard:
multiplicative heavy-tailed noise, diurnal/weekly seasonality that differs by
tier and region (time-zone phase), per-entity hidden scale, level shifts
(deploys), shared regional load shocks, and rare spikes.
"""
import numpy as np
import pandas as pd
from .constants import TIERS, REGIONS

TIER_PARAMS = {
    #          cpu_unit mem_unit amp  peak wkend sigma rho
    "serving": (1.0, 2.0, 0.55, 14, 0.70, 0.18, 0.55),
    "batch":   (2.5, 4.0, 0.60, 2,  1.25, 0.35, 0.40),
    "stream":  (1.6, 3.0, 0.20, 12, 0.92, 0.22, 0.60),
    "storage": (0.4, 6.0, 0.15, 10, 1.00, 0.12, 0.70),
}
REGION_UTC_OFFSET = {"us": -6, "eu": 1, "asia": 8, "sa": -3}


def _ar1(rng, n, T, sigma, rho):
    e = np.zeros((n, T))
    z = rng.standard_normal((n, T))
    s = np.sqrt(1 - rho**2)
    e[:, 0] = sigma * z[:, 0]
    for t in range(1, T):
        e[:, t] = rho * e[:, t - 1] + s * sigma * z[:, t]
    return e


def generate(n_entities=600, days=36, seed=7, start="2026-01-05") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    E, T = n_entities, days * 24
    tier = rng.choice(TIERS, E, p=[0.4, 0.25, 0.2, 0.15])
    region = rng.choice(REGIONS, E, p=[0.4, 0.3, 0.2, 0.1])
    shards = np.clip(np.round(np.exp(rng.normal(2.5, 1.0, E))), 1, 512).astype(int)
    replicas = rng.choice([1, 3, 5], E, p=[0.2, 0.6, 0.2])
    fanout = np.clip(rng.poisson(6, E) + 1, 1, 40)

    P = np.array([TIER_PARAMS[t] for t in tier])
    cpu_u, mem_u, amp, peak, wk, sig, rho = P.T
    off = np.array([REGION_UTC_OFFSET[r] for r in region])

    ts = pd.date_range(start, periods=T, freq="h")
    hour = ts.hour.values[None, :]
    dow = ts.dayofweek.values[None, :]
    local = (hour + off[:, None]) % 24
    diurnal = 1 + amp[:, None] * np.cos(2 * np.pi * (local - peak[:, None]) / 24)
    weekly = np.where(dow >= 5, wk[:, None], 1.0)

    u_cpu = np.exp(rng.normal(0, 0.12, E))
    u_mem = np.exp(rng.normal(0, 0.10, E))
    g = rng.normal(0.08, 0.06, E)
    trend = 1 + g[:, None] * (np.arange(T)[None, :] / T)
    step = np.ones((E, T))
    for i in np.where(rng.random(E) < 0.2)[0]:
        t0 = rng.integers(int(0.3 * T), int(0.9 * T))
        step[i, t0:] = np.exp(rng.normal(0, 0.10))

    # shared regional shock (violates independence across entities on purpose)
    common = _ar1(rng, len(REGIONS), T, 0.06, 0.9)
    ridx = np.array([REGIONS.index(r) for r in region])
    shock = common[ridx]
    noise = np.zeros((E, T))
    for tname in TIERS:
        m = tier == tname
        if m.any():
            noise[m] = _ar1(rng, int(m.sum()), T, TIER_PARAMS[tname][5], TIER_PARAMS[tname][6])
    spike = np.where(rng.random((E, T)) < 0.008, rng.uniform(1.5, 3.0, (E, T)), 1.0)

    cpu_base = shards * cpu_u * replicas**0.25 * (1 + 0.02 * fanout) * u_cpu
    cpu = cpu_base[:, None] * diurnal * weekly * trend * step * np.exp(shock + noise) * spike

    mem_base = shards * mem_u * np.sqrt(replicas) * (1 + 0.05 * fanout) * u_mem
    mem_noise = _ar1(rng, E, T, 0.05, 0.97)
    mem = (mem_base[:, None] * (1 + 0.3 * (diurnal - 1)) * trend**0.5 * step
           * np.exp(0.3 * (shock + noise) + mem_noise))

    return pd.DataFrame({
        "entity_id": np.repeat(np.arange(E, dtype=np.int32), T),
        "ts": np.tile(ts.values, E),
        "tier": np.repeat(tier, T),
        "region": np.repeat(region, T),
        "n_shards": np.repeat(shards, T),
        "replicas": np.repeat(replicas, T),
        "fanout": np.repeat(fanout, T),
        "cpu_cores": cpu.ravel(),
        "mem_gb": mem.ravel(),
    })
