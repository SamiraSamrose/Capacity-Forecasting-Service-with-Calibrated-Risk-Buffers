#!/usr/bin/env python
"""Reproducible benchmark: RF(log) + calibrated buffers vs last-run / seasonal-naive baselines.

    python scripts/benchmark.py --entities 600 --days 36 --trees 40
Writes results/results.json, results/RESULTS.md, artifacts/model.joblib, artifacts/series_sample.json
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from capfc import metrics as M
from capfc.calibration import LogResidualCalibrator, conformal_quantile
from capfc.constants import LEVELS, TIERS
from capfc.ingest import load_raw
from capfc.features import design_matrix
from capfc.pipeline import WARMUP_DAYS, fit_calibrated, prepare, split

ALL = ("temporal", "topology", "history")


def evaluate(y, p, ups, tier):
    r = {"mdape": M.mdape(y, p), "mape": M.mape(y, p)}
    for l in LEVELS:
        k = f"p{int(l * 100)}"
        r[f"cov_{k}"] = M.coverage(y, ups[l])
        r[f"overhead_{k}"] = M.overhead(y, ups[l])
        r[f"excess_{k}"] = M.excess_capacity(y, ups[l])
        r[f"min_tier_cov_{k}"] = min(M.by_group_coverage(y, ups[l], tier).values())
    return r


def baseline_eval(d, ca, te, col):
    """Baseline point forecast + its own conformal buffers (fair, equal-coverage comparison)."""
    pb_ca, pb_te = np.exp(d.loc[ca, col]) if col == "lag_h_log" else d.loc[ca, col], \
                   np.exp(d.loc[te, col]) if col == "lag_h_log" else d.loc[te, col]
    ok_ca, ok_te = np.isfinite(pb_ca) & (pb_ca > 0), np.isfinite(pb_te) & (pb_te > 0)
    cal = LogResidualCalibrator().fit(pb_ca[ok_ca], d.loc[ca, "y"][ok_ca], d.loc[ca, "tier"][ok_ca].values)
    y, tier = d.loc[te, "y"][ok_te].values, d.loc[te, "tier"][ok_te].values
    p = pb_te[ok_te].values
    return evaluate(y, p, {l: cal.upper(p, tier, l) for l in LEVELS}, tier), ok_te


def fleet_eval(m, d, X, ca, te, rng, draws=400):
    """Fleet-total p90/p99 per hour: sum-of-quantiles vs independent MC vs fleet-level conformal."""
    pc, pt = m.predict(X[ca]), m.predict(X[te])
    cal_ts = pd.DataFrame({"ts": d.loc[ca, "ts"].values, "y": d.loc[ca, "y"].values, "p": pc}).groupby("ts").sum()
    te_df = pd.DataFrame({"ts": d.loc[te, "ts"].values, "y": d.loc[te, "y"].values, "p": pt,
                          "tier": d.loc[te, "tier"].values, "u99": m.calibrator.upper(pt, d.loc[te, "tier"].values, .99),
                          "u90": m.calibrator.upper(pt, d.loc[te, "tier"].values, .90)})
    rc = np.log(cal_ts["y"] / cal_ts["p"]).values
    rows = {"sum_of_quantiles": [], "independent_mc": [], "fleet_conformal": []}
    actual = []
    for ts, g in te_df.groupby("ts"):
        sy, sp = g["y"].sum(), g["p"].sum()
        actual.append(sy)
        res = m.calibrator.draw(g["tier"].values, draws, rng)
        tot = (g["p"].values[:, None] * np.exp(res)).sum(0)
        rows["sum_of_quantiles"].append((g["u90"].sum(), g["u99"].sum()))
        rows["independent_mc"].append((np.quantile(tot, .9), np.quantile(tot, .99)))
        rows["fleet_conformal"].append((sp * np.exp(conformal_quantile(rc, .9)), sp * np.exp(conformal_quantile(rc, .99))))
    actual = np.array(actual)
    out = {}
    for k, v in rows.items():
        v = np.array(v)
        out[k] = {"cov_p90": M.coverage(actual, v[:, 0]), "cov_p99": M.coverage(actual, v[:, 1]),
                  "overhead_p99": M.overhead(actual, v[:, 1]), "n_hours": int(len(actual))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entities", type=int, default=600)
    ap.add_argument("--days", type=int, default=36)
    ap.add_argument("--trees", type=int, default=40)
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--input", default="synthetic",
                    help="synthetic | parquet:<path|gs://..> | bigquery[:<project.dataset.table>]")
    ap.add_argument("--out", default="results")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--no-ablation", action="store_true")
    a = ap.parse_args()
    Path(a.out).mkdir(exist_ok=True, parents=True)
    Path(a.artifacts).mkdir(exist_ok=True, parents=True)
    t0 = time.time()
    raw = load_raw(a.input, entities=a.entities, days=a.days, seed=a.seed)
    n_hours = int((raw["ts"].max() - raw["ts"].min()).total_seconds() // 3600) + 1
    n_days = n_hours // 24
    if n_days < WARMUP_DAYS + 14 + 6 + 1:
        raise SystemExit(f"need at least {WARMUP_DAYS + 14 + 6 + 1} days of history, got {n_days}")
    res = {"meta": {"records_total": int(len(raw)), "entities": int(raw["entity_id"].nunique()), "days": n_days,
                    "input": a.input,
                    "horizon_h": a.horizon, "trees": a.trees, "seed": a.seed}, "targets": {}}
    bundle = {"horizon": a.horizon, "targets": {}}
    series = {}
    rng = np.random.default_rng(0)

    for target in ("cpu", "mem"):
        d = prepare(raw, target, a.horizon)
        X = design_matrix(d)
        tr, ca, te = split(d)
        res["meta"].setdefault("rows_modeled", int(len(d)))
        res["meta"].update({"train_rows": int(tr.sum()), "cal_rows": int(ca.sum()), "test_rows": int(te.sum())})
        T = {}
        # baselines
        T["baseline_last_run"], ok = baseline_eval(d, ca, te, "lag_h_log")
        T["baseline_seasonal_naive_7d"], _ = baseline_eval(d, ca, te, "lag_168")
        # main + fallback
        variants = {"full": (ALL, True), "no_history(fallback)": (("temporal", "topology"), True)}
        if target == "cpu" and not a.no_ablation:
            variants.update({"no_log_transform": (ALL, False), "no_temporal": (("topology", "history"), True),
                             "no_topology": (("temporal", "history"), True)})
        models, timing = {}, {}
        for name, (groups, lg) in variants.items():
            s = time.time()
            m = fit_calibrated(d, X, tr, ca, groups, lg, a.trees)
            timing[name] = time.time() - s
            models[name] = m
            p, ups = m.predict_interval(X[te], d.loc[te, "tier"].values)
            T[name] = evaluate(d.loc[te, "y"].values, p, ups, d.loc[te, "tier"].values)
            print(target, name, f"MdAPE={T[name]['mdape']:.4f}", f"cov90={T[name]['cov_p90']:.3f}", f"cov99={T[name]['cov_p99']:.3f}", f"{timing[name]:.0f}s", flush=True)
        full = models["full"]
        # calibration ablation: global (non-Mondrian) buffers on the same point model
        gc = LogResidualCalibrator(mondrian=False).fit(full.predict(X[ca]), d.loc[ca, "y"].values, d.loc[ca, "tier"].values)
        p = full.predict(X[te]); tier_te = d.loc[te, "tier"].values
        T["full_global_calibration"] = evaluate(d.loc[te, "y"].values, p, {l: gc.upper(p, tier_te, l) for l in LEVELS}, tier_te)
        # headline stats
        y_te = d.loc[te, "y"].values
        ape_m = M.ape(y_te, p)
        ape_b = M.ape(y_te[ok.values], np.exp(d.loc[te, "lag_h_log"].values[ok.values]))
        lo, hi = M.cluster_bootstrap_reduction(ape_m[ok.values], ape_b, d.loc[te, "entity_id"].values[ok.values])
        base = T["baseline_last_run"]["mdape"]
        T["headline"] = {"mdape_reduction_vs_last_run": 1 - T["full"]["mdape"] / base,
                         "mdape_reduction_ci95": [lo, hi],
                         "p99_buffer_cost_reduction_vs_last_run": 1 - T["full"]["overhead_p99"] / T["baseline_last_run"]["overhead_p99"],
                         "p99_excess_capacity_reduction_vs_last_run": 1 - T["full"]["excess_p99"] / T["baseline_last_run"]["excess_p99"]}
        # latency
        xs = X[te].iloc[:1000]
        lat = []
        for _ in range(10):
            s = time.time(); full.predict_interval(xs, d.loc[xs.index, "tier"].values); lat.append(time.time() - s)
        T["latency_ms_per_1000_rows_p50"] = float(np.median(lat) * 1000)
        T["fit_seconds"] = timing
        if target == "cpu":
            T["fleet"] = fleet_eval(full, d, X, ca, te, rng)
        res["targets"][target] = T
        bundle["targets"][target] = {"primary": full, "fallback": models["no_history(fallback)"]}
        # dashboard series: last 7 test days, 2 entities per tier
        pt, ups = full.predict_interval(X[te], d.loc[te, "tier"].values)
        tdf = d.loc[te, ["entity_id", "ts", "tier", "region", "y", "lag_h_log"]].copy()
        tdf["pred"], tdf["p90"], tdf["p99"] = pt, ups[.9], ups[.99]
        tdf["base"] = np.exp(tdf["lag_h_log"])
        ents = [e for t in TIERS for e in tdf[tdf.tier == t].entity_id.unique()[:2]]
        series[target] = {str(e): {"tier": g.tier.iloc[0], "region": g.region.iloc[0],
                                   "points": [{"ts": str(r.ts), "actual": round(r.y, 3), "pred": round(r.pred, 3),
                                               "p90": round(r.p90, 3), "p99": round(r.p99, 3), "base": round(r.base, 3)}
                                              for r in g.tail(168).itertuples()]}
                          for e, g in ((e, tdf[tdf.entity_id == e]) for e in ents)}

    res["meta"]["wall_seconds"] = time.time() - t0
    Path(a.out, "results.json").write_text(json.dumps(res, indent=2))
    Path(a.artifacts, "series_sample.json").write_text(json.dumps(series))
    Path(a.artifacts, "results.json").write_text(json.dumps(res))
    bundle["trained_on"] = res["meta"]
    joblib.dump(bundle, Path(a.artifacts, "model.joblib"), compress=3)
    Path(a.out, "RESULTS.md").write_text(render(res))
    print(render(res))


def pct(x):
    return f"{100 * x:.1f}%"


def render(res):
    m = res["meta"]
    L = [f"**Scale:** {m['records_total']:,} raw (entity, hour) records ({m['entities']} entities x {m['days']} days); "
         f"{m['rows_modeled']:,} modeled rows after warm-up; train/cal/test = {m['train_rows']:,}/{m['cal_rows']:,}/{m['test_rows']:,} "
         f"(chronological split); {m['horizon_h']}h-ahead forecasts; {m['trees']} trees.\n"]
    for tg, T in res["targets"].items():
        h = T["headline"]
        L.append(f"### {tg.upper()}: held-out test\n")
        L.append("| Model | MdAPE | MAPE | p90 cov | p99 cov | min-tier p99 cov | p99 buffer (median prov/actual) | p99 idle capacity |")
        L.append("|---|---|---|---|---|---|---|---|")
        for k, v in T.items():
            if isinstance(v, dict) and "mdape" in v:
                L.append(f"| {k} | {pct(v['mdape'])} | {pct(v['mape'])} | {pct(v['cov_p90'])} | {pct(v['cov_p99'])} | "
                         f"{pct(v['min_tier_cov_p99'])} | {v['overhead_p99']:.2f}x | {pct(v['excess_p99'])} |")
        L.append(f"\n**MdAPE reduction vs last-run baseline: {pct(h['mdape_reduction_vs_last_run'])}** "
                 f"(95% entity-cluster bootstrap CI {pct(h['mdape_reduction_ci95'][0])} to {pct(h['mdape_reduction_ci95'][1])}). "
                 f"p99 buffer cost reduction at matched calibration: {pct(h['p99_buffer_cost_reduction_vs_last_run'])}; "
                 f"p99 idle-capacity reduction: {pct(h['p99_excess_capacity_reduction_vs_last_run'])}. "
                 f"Inference p50: {T['latency_ms_per_1000_rows_p50']:.0f} ms / 1000 rows.\n")
        if "fleet" in T:
            L.append("Fleet-total (all entities, per hour) buffers:\n")
            L.append("| Method | p90 cov | p99 cov | p99 prov/actual |")
            L.append("|---|---|---|---|")
            for k, v in T["fleet"].items():
                L.append(f"| {k} | {pct(v['cov_p90'])} | {pct(v['cov_p99'])} | {v['overhead_p99']:.3f}x |")
            L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    main()
