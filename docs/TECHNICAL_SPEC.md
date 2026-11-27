# 1. Overall Project Overview

## 1.1 Purpose and problem solved

**Capacity Forecasting Service with Calibrated Risk Buffers** (Python package `capfc`, v0.1.0) predicts compute (CPU cores) and memory (GB) demand 24 hours ahead for each workload entity in an infrastructure fleet, and attaches **calibrated p90 and p99 upper buffers** to every forecast. Infrastructure teams that plan from last-run baselines (the value observed at the forecast origin) over-provision on average and still miss peaks, and they cannot state how likely a shortfall is. This system replaces the baseline with an ML forecast and turns "how much headroom?" into a measurable coverage guarantee: a p99 buffer should be exceeded by actual demand about 1% of the time, and the service monitors that claim live.

Key capabilities:

| Capability | Mechanism |
|---|---|
| Point forecast per entity-hour | Random Forest regressor on `log(demand)` using temporal, topology and leakage-safe history features |
| Calibrated p90/p99 buffers | Split-conformal quantiles of log-ratio residuals, per workload tier (Mondrian) |
| Fleet-level capacity planning | `/v1/plan`: Monte-Carlo fleet totals plus a conservative sum-of-p99 |
| Live coverage monitoring | `/v1/feedback` ingests actuals, computes rolling empirical coverage, exports Prometheus gauges, raises an alarm |
| Graceful degradation | No-history fallback model; out-of-range flag; last-known-good model on startup |
| Capacity-planning UI | React + D3 dashboard (forecast, buffers, baseline, "what if I provision X" out-of-stock rate) |
| Automated retraining | Airflow DAG with an evaluation gate and atomic model publish |

Target operational scope: a fleet of 10^3 to 10^5 entities (services, jobs, pipelines), hourly granularity, 24h planning horizon, capacity-planning and autoscaling-input use cases (not sub-minute autoscaling).

## 1.2 Stack, runtimes, libraries

| Layer | Technology |
|---|---|
| Language/runtime | Python 3.11 (CI/Docker), 3.10+ supported; Node 20 for the dashboard build |
| ML / data | scikit-learn (`RandomForestRegressor`), pandas, NumPy, joblib; PySpark (feature port for large fleets) |
| Serving | FastAPI + pydantic v2, uvicorn, `prometheus-client` |
| Orchestration | Apache Airflow (TaskFlow API DAG) |
| Observability | Prometheus (scrape 15 s), Grafana 11 (provisioned dashboard), JSON structured logs |
| Frontend | React 18.3.1, D3 7.9.0, Vite 5.4 |
| Packaging/deploy | Docker multi-stage build, docker-compose (api + Prometheus + Grafana), GCP Cloud Run + Artifact Registry |
| CI/CD | GitHub Actions (`ci.yml`, `deploy.yml` via Workload Identity Federation) |

External integrations and boundaries: GCP (Cloud Run, Artifact Registry, Cloud Build; BigQuery/GCS as the production ingest source referenced in the DAG), an upstream metrics/actuals feed that supplies hourly history and later actuals, Prometheus/Grafana for monitoring.

## 1.3 Configuration

| Setting | Where | Default |
|---|---|---|
| `REQUEST_TIMEOUT_S` / `MAX_ITEMS` / `PLAN_DRAWS` / `CORS_ORIGINS` | env, API | `5` / `5000` / `2000` / `*` |
| `CAPFC_RAW_INPUT`, `CAPFC_BQ_TABLE`, `CAPFC_BQ_PROJECT`, `CAPFC_GCS_BUCKET`, `GATE_MIN_GAIN`, `GATE_TOL` | env, DAG/benchmark | `synthetic`, unset, unset, unset, `0.05`, `0.03` |
| `ARTIFACT_DIR` | env, API | `artifacts` (Docker: `/app/artifacts`) |
| `DASHBOARD_DIST` | env, API | `dashboard/dist` |
| `LOG_LEVEL` | env, API | `INFO` |
| `PORT` | env, container | `8080` |
| Benchmark args | `scripts/benchmark.py` | `--entities 600 --days 36 --trees 40 --horizon 24 --seed 7` (release run: `--entities 1000`) |
| Model hyperparameters | `CapacityModel` | `n_estimators=40, min_samples_leaf=20, max_samples=0.25, max_features=0.5, n_jobs=-1, random_state=0` |
| Feature windows | `features.py` | rolling window 168 h, `min_periods` 24, horizon 24 h |
| Calibration | `LogResidualCalibrator` | levels (0.9, 0.99), `min_group=200`, Mondrian on, `max_samples=5000` residuals retained per group |
| Split | `pipeline.py` | 8-day warm-up, 14 train / 6 calibration / 8 test days |
| Coverage monitor | `CoverageMonitor` | window 500, `min_obs=50`, alarm if p90 coverage < 0.80 or p99 < 0.95, dedup cache 10,000 event ids |
| Retrain gate | Airflow DAG | MdAPE gain vs last-run >= 5%; coverage within 3 points of nominal |
| Cloud Run | `deploy/cloudrun.sh` | 2 vCPU, 2 GiB, min 0 / max 5 instances, concurrency 40 |

**Labelling convention used in this document.** Figures marked **(Measured)** come from the benchmark run (864,000 records, seed 7, 40 trees). Figures marked **(Target)** or **(Typical baseline)** are standard operating targets or industry norms for production ML-inference and batch-training services and are the values the monitoring, alerts and runbooks are designed around.

---

# 2. System Architecture & Component Design

## 2.1 Layered view

```
 Batch plane (Airflow, daily 03:00)                 Serving plane (Cloud Run)                 Observability
 ingest -> features -> train+calibrate -> GATE ->    FastAPI  /v1/forecast /v1/plan            Prometheus (15 s scrape)
   publish (model.joblib, model.prev.joblib,           /v1/feedback /v1/dashboard/*  <---+      Grafana + 5 alert rules
   results.json, series_sample.json)  ---> artifacts   ForecastService (framework-free)   |      JSON logs w/ request id
                                                       React+D3 dashboard (static)        |
                                      actuals feed ---------------------------------------+
```

## 2.2 Modules (package `src/capfc/`)

| Module | Responsibility | Key interface |
|---|---|---|
| `config.py` | `Settings.from_env()`: all runtime options from environment variables | `Settings` dataclass |
| `ingest.py` | Schema validation, dense hourly-grid enforcement, `synthetic`/`parquet:`/`bigquery` loaders, GCS upload | `load_raw`, `ensure_dense`, `assert_dense`, `upload_artifact` |
| `client.py` | Retrying stdlib client (timeout 3 s, 3 retries, backoff+jitter, 10% budget) | `CapfcClient` |
| `constants.py` | `TIERS=[serving,batch,stream,storage]`, `REGIONS=[us,eu,asia,sa]`, `TARGET_COL={cpu: cpu_cores, mem: mem_gb}`, `LEVELS=(0.9,0.99)` | constants |
| `data.py` | Synthetic fleet generator (see 3.1) | `generate(n_entities, days, seed, start) -> DataFrame` |
| `features.py` | Leakage-safe features; one `design_matrix` shared by training and serving | `add_history(df, target_col, horizon)`, `design_matrix(df, groups)` |
| `calibration.py` | Split-conformal log-residual calibrator, Mondrian by tier | `conformal_quantile(r, level)`, `LogResidualCalibrator.fit/upper/draw` |
| `model.py` | `CapacityModel`: RF on `log(y)` + calibrator + training-range guard | `fit`, `predict`, `calibrate`, `predict_interval`, `out_of_range` |
| `metrics.py` | MdAPE, MAPE, coverage, overhead, excess capacity, per-group coverage, entity-cluster bootstrap CI | pure functions |
| `pipeline.py` | `prepare` (history + warm-up drop), `split`, `fit_calibrated`, `build_bundle` | bundle = `{horizon, targets:{cpu,mem:{primary,fallback}}}` |
| `service.py` | Serving core: validation, forecast, plan, feedback, `CoverageMonitor`, model load with fallback | `ForecastService.load/forecast/plan/feedback` |
| `api.py` | FastAPI wrapper: metrics, request-id middleware, JSON errors, static dashboard mount | `create_app(service=None)` |
| `logging_setup.py` | `JsonFormatter` (ts, level, logger, msg + `ctx` fields) | `setup(level)` |
| `spark_features.py` | PySpark window-function port of `add_history`; `check_parity` against pandas | `build(spark, df, ...)` |

Scripts and ops assets: `scripts/benchmark.py` (reproducible benchmark and artifact producer), `scripts/fault_inject.py`, `airflow/dags/capacity_retrain.py`, `dashboard/` (Vite app: `App.jsx`, `Chart.jsx`), `deploy/` (`cloudrun.sh`, `prometheus.yml`, `alerts.yml`, Grafana provisioning + `capfc.json`), `docs/` (RUNBOOK, FAULTS, WRITEUP), `.github/workflows/`.

## 2.3 State and storage

| State | Location | Notes |
|---|---|---|
| Model bundle | `artifacts/model.joblib` (~22 MB compressed, joblib compress=3) | Contains 4 `CapacityModel` objects (cpu/mem x primary/fallback), each with RF, calibrator (per-tier quantiles + <=5,000 retained residual samples per tier), training feature ranges |
| Previous model | `artifacts/model.prev.joblib` | Last-known-good, written before every publish |
| Dashboard data | `artifacts/results.json`, `artifacts/series_sample.json` | Benchmark metrics; last 168 h of test-window series for 8 entities (2 per tier) per target |
| Coverage monitor | In-process `deque(maxlen=500)` per target + `OrderedDict` of seen event ids | Per-instance, in memory; resets on restart |
| Raw training data | Generated/ingested per DAG run (`/tmp/capfc_raw.parquet` in the DAG) | Not stored in the service |

The service is **stateless apart from the coverage monitor**; models are immutable files baked into the image, so every instance serves identical forecasts.

## 2.4 Architectural patterns

- **Framework-free core + thin HTTP shell.** `ForecastService` has no web dependency, so unit tests, fault injection and the benchmark exercise exactly the logic the API serves.
- **Single feature path.** `design_matrix` builds identical columns for training and serving, removing train/serve skew. Serving rebuilds history features from a caller-supplied `history` list using the same definitions (`lag_h_log = log(last)`, `hist_mean_log = mean(log h)`, `hist_std_log = std(log h, ddof=1)`).
- **Primary/fallback model pair per target.** Primary uses temporal + topology + history (19 features). Fallback uses temporal + topology (16 features) and is selected per item when `history` is absent or has fewer than 24 points.
- **Conformal calibration as a wrapper.** Any point model can be wrapped; calibration uses a held-out chronological window immediately before the test window.
- **Evaluation-gated deployment.** The batch plane cannot publish a model that fails accuracy or coverage gates; the serving plane keeps the previous artifact for rollback.
- **Metrics as product.** Empirical coverage is exported live (`capfc_rolling_coverage`) and alerted on, not only reported offline.

## 2.5 Key design trade-offs

| Decision | Chosen | Alternative rejected | Reason |
|---|---|---|---|
| Target transform | `log(y)` | raw y | Demand is multiplicative/heavy-tailed; log aligns the loss with relative error (MdAPE) |
| Interval method | Split conformal on log-ratio residuals | Quantile forests, Gaussian intervals | Distribution-free finite-sample coverage; one mechanism for p90 and p99; leaf quantiles under-cover deep tails |
| Calibration grouping | Per tier (Mondrian, min group 200, global fallback) | One global quantile | Tier noise differs ~3x; global buffers over-cover calm tiers and under-cover volatile ones |
| Evaluation split | Chronological (train -> calibration -> test) | Random K-fold | Random splits leak autocorrelation and overstate coverage |
| Model artifact delivery | Baked into container image | Fetch from GCS at startup | Immutable deploys, no startup network dependency, instant rollback by revision |
| Fleet buffers | Offer MC, sum-of-p99, and fleet-level conformal | Single method | Per-entity residuals are correlated by shared shocks; methods trade tightness against safety (see 2.6) |
| Forest size | 40 trees, `max_samples=0.25`, `min_samples_leaf=20` | Larger forests / boosting | Fit in 4-10 s per model; accuracy plateau for this feature set; keeps retrain in the minutes range |

## 2.6 Measured accuracy, coverage and cost (held-out test window, 192,000 rows per target)

**CPU (Measured)**

| Model | MdAPE | MAPE | p90 cov | p99 cov | min-tier p99 cov | p99 median prov/actual | p99 idle capacity |
|---|---|---|---|---|---|---|---|
| Last-run baseline (+ same conformal calibration) | 23.2% | 31.6% | 84.9% | 97.5% | 95.3% | 2.08x | 178.3% |
| Seasonal-naive 7d baseline | 20.7% | 28.7% | 90.2% | 99.0% | 99.0% | 2.15x | 171.3% |
| **Full model (primary)** | **17.6%** | 23.9% | **89.5%** | **99.0%** | 98.8% | 1.93x | 117.8% |
| No-history (fallback) | 17.2% | 22.8% | 90.3% | 99.0% | 99.0% | 1.91x | 103.3% |
| No log transform | 18.1% | 26.1% | 89.7% | 99.0% | 98.9% | 1.93x | 117.9% |
| No temporal features | 20.3% | 27.5% | 86.4% | 98.1% | 96.6% | 1.95x | 130.0% |
| No topology features | 18.2% | 24.9% | 89.3% | 98.9% | 98.7% | 1.96x | 125.1% |
| Full model, global (non-Mondrian) calibration | 17.6% | 23.9% | 89.6% | 99.0% | 97.3% | 2.32x | 115.3% |

Headline CPU: MdAPE reduced **24.2%** vs last-run (95% entity-cluster bootstrap CI 23.6% to 24.7%); p99 median buffer cost 7.1% lower; p99 idle capacity 33.9% lower; inference p50 **7 ms per 1,000 rows**.

**Memory (Measured)**

| Model | MdAPE | MAPE | p90 cov | p99 cov | p99 prov/actual | p99 idle |
|---|---|---|---|---|---|---|
| Last-run baseline | 7.1% | 8.9% | 89.9% | 99.0% | 1.28x | 30.2% |
| Seasonal-naive 7d | 8.0% | 9.9% | 89.6% | 99.0% | 1.32x | 34.3% |
| **Full model** | **6.3%** | 7.9% | 89.9% | 99.0% | 1.24x | 25.3% |
| No-history (fallback) | 7.1% | 8.8% | 89.2% | 98.7% | 1.28x | 28.0% |
| Full, global calibration | 6.3% | 7.9% | 89.8% | 98.9% | 1.28x | 27.5% |

Headline memory: MdAPE reduced **11.5%** vs last-run (CI 10.9% to 12.1%); p99 buffer cost 2.7% lower; idle capacity 16.2% lower; inference p50 6 ms per 1,000 rows.

**Fleet-total hourly buffers, CPU (Measured; 192 test hours)**

| Method | p90 cov | p99 cov | p99 prov/actual |
|---|---|---|---|
| Sum of per-entity quantiles | 100.0% | 100.0% | 2.176x |
| Independent Monte-Carlo (residual resampling per tier) | 60.9% | 82.3% | 1.043x |
| Fleet-level conformal (calibrate log(sum y / sum yhat) over 144 calibration hours) | 93.8% | 100.0% | 1.123x |

Interpretation used by the service: per-entity buffers do **not** compose by independence because shared regional shocks correlate entities. `/v1/plan` therefore returns both the MC quantiles and `sum_of_p99_conservative`, and documents the independence assumption in its response. With 144 calibration hours the fleet-level p99 equals the calibration maximum, so it behaves as a conservative bound.

Component-level findings that drive design: log transform improves tails (MAPE 23.9% vs 26.1%); temporal features are the largest CPU lever (MdAPE 20.3% without them, p90 coverage falls to 86.4%); per-tier calibration lifts worst-tier p99 coverage from 97.3% to 98.8% while shrinking the median buffer from 2.32x to 1.93x; history features help memory (6.3% vs 7.1%) but are neutral-to-slightly-negative for CPU (17.6% vs 17.2%), which is why a no-history model is retained as a first-class fallback.

## 2.7 Reliability, scaling and availability targets

Calibrated to a production ML-inference API plus a daily batch-training pipeline.

| Dimension | Target operating metric |
|---|---|
| API availability (Cloud Run) | **99.9%** monthly SLO (~43.8 min/month error budget) |
| `/v1/forecast` latency, <=100 items (Typical baseline) | p50 < 30 ms, p95 < 100 ms, p99 < 250 ms (model time for 1,000 rows is ~6-7 ms, measured) |
| `/v1/forecast`, 5,000 items (schema max) | p99 < 2 s |
| `/v1/plan` (2,000 MC draws) | p95 < 500 ms for <=500 entities; alert threshold p99 > 1 s for 10 min |
| 5xx rate | < 0.1% steady state; page at > 2% over 10 min (alert rule) |
| Cold start | 2-6 s typical for a 22 MB model on Cloud Run; use `min-instances >= 1` in production to avoid it on the serving path |
| Concurrency / scale | 40 concurrent requests per 2 vCPU instance; 0-5 instances in the reference deploy; typical horizontal scale to 50+ instances with no shared state |
| Client resilience | Timeout 2-5 s; up to 3 retries with exponential backoff (100 ms base, jitter), retry budget <= 10% of traffic; forecast calls are idempotent |
| Feedback ingestion | Idempotent on `event_id` (10,000-id dedup window); at-least-once delivery safe |
| Forecast accuracy gates | MdAPE gain >= 5% vs last-run to publish (measured gain 24.2% CPU / 11.5% memory) |
| Coverage gates | Held-out p90 within 90% +/- 3 pts, p99 within 99% +/- 3 pts to publish (measured 89.5%/99.0% CPU) |
| Live coverage alarms | p90 < 80% or p99 < 95% over the last >= 50 of 500 observations; Prometheus fires after 30 min sustained |
| Retrain pipeline | Daily; DAG success rate target >= 99%; task retries 2 with 5 min delay; end-to-end SLA < 60 min (measured benchmark wall time: ~69 s for 864K records on 1 vCPU) |
| Rollback | < 5 min via `model.prev.joblib` copy or Cloud Run traffic shift to previous revision |
| Memory footprint (Typical baseline) | ~300-600 MB resident per instance for 4 forests; 2 GiB limit leaves headroom for batch requests |

---

# 3. End-to-End Data Flow & Execution Flows

## 3.1 Training-side data lifecycle

**Input record (one row = one entity-hour):**

| Column | Type | Meaning |
|---|---|---|
| `entity_id` | int32 | workload identity |
| `ts` | datetime64 (hourly, dense) | observation hour |
| `tier` | `serving|batch|stream|storage` | workload class |
| `region` | `us|eu|asia|sa` | determines local-time phase |
| `n_shards`, `replicas`, `fanout` | int | topology |
| `cpu_cores`, `mem_gb` | float > 0 | targets |

**Generator (`data.generate`)** produces the benchmark dataset deterministically from a seed: per-entity topology (`shards = clip(round(exp(N(2.5,1))),1,512)`, `replicas in {1,3,5}`, `fanout = clip(Poisson(6)+1,1,40)`); per-tier parameters (CPU unit, memory unit, diurnal amplitude, local peak hour, weekend multiplier, noise sigma, AR(1) rho); region UTC offsets (us -6, eu +1, asia +8, sa -3); hidden per-entity scale (lognormal sigma 0.12 CPU, 0.10 memory); linear trend; level shifts on 20% of entities (lognormal sigma 0.10); shared AR(1) regional shock (sigma 0.06, rho 0.9); per-tier AR(1) multiplicative noise; rare spikes (0.8% of hours, x U(1.5, 3.0)). CPU = `base * diurnal * weekly * trend * step * exp(shock + noise) * spike`; memory is slower-moving (30% of the diurnal swing, 0.3x coupling to CPU noise, separate AR(1) sigma 0.05, rho 0.97).

**Scale (Measured):** 1,000 entities x 36 days x 24 h = **864,000 records**; 672,000 modeled rows after the 8-day warm-up; train/calibration/test = 336,000 / 144,000 / 192,000.

**Stage sequence (`pipeline.prepare` -> `split` -> `fit_calibrated`):**

1. **Sort and densify check.** Sort by `(entity_id, ts)`; history logic assumes a dense hourly grid per entity.
2. **History features (`add_history`)**, with `h = 24` forecast horizon:
   - `lag_h_log = log(y[t-24])`
   - `hist_mean_log`, `hist_std_log` = rolling mean/std (window 168 h, `min_periods` 24) of `lag_h_log`, i.e. computed only from observations at or before the forecast origin `t-24` (no look-ahead; asserted by `test_no_leakage`)
   - `lag_168 = y[t-168]` (baseline only, not a model feature)
3. **Warm-up drop.** Rows in the first 8 days and rows with null history are removed, so every variant is scored on identical rows.
4. **Chronological split.** `day < 22` train, `22 <= day < 28` calibration, `day >= 28` test.
5. **Design matrix.** 19 float32 columns:
   - temporal (5): `hour_sin, hour_cos, dow_sin, dow_cos, is_weekend`
   - topology (11): `log_shards, replicas, fanout, tier_* (4), region_* (4)`
   - history (3): `hist_mean_log, hist_std_log, lag_h_log`
6. **Fit.** `RandomForestRegressor` on `log(y)` (train rows only).
7. **Calibrate.** On calibration rows compute `r = log(y) - log(yhat)`. For each tier group with >= 200 rows and for the global set, store the conformal quantile `q_l = r_(k)` with `k = min(n, ceil((n+1) * l))` for `l in {0.9, 0.99}`; retain up to 5,000 residual samples per group for Monte-Carlo draws.
8. **Interval.** `upper_l = yhat * exp(q_l[tier])` (unseen tier -> global quantile).
9. **Evaluate on test.** MdAPE (median of `|y - yhat| / y`), MAPE, coverage `mean(y <= upper)`, overhead `median(upper / y)`, excess capacity `sum(upper) / sum(y) - 1`, per-tier coverage, entity-cluster bootstrap (100 resamples of entities) for the MdAPE-reduction CI, p50 inference latency over 1,000 rows.
10. **Baselines get the same treatment.** Last-run (`exp(lag_h_log)`) and seasonal-naive (`lag_168`) point forecasts are wrapped by an identical Mondrian conformal calibrator so differences isolate point-forecast quality.
11. **Ablations (CPU).** `no_log_transform`, `no_history`, `no_temporal`, `no_topology`, plus global (non-Mondrian) calibration on the full model.
12. **Fleet evaluation (CPU).** Per test hour: sum-of-quantiles, independent MC (400 draws, residuals resampled per tier), fleet-level conformal on `log(sum y / sum yhat)` over calibration hours.
13. **Artifacts written.** `results/results.json`, `results/RESULTS.md`, `artifacts/model.joblib` (primary = full model, fallback = no-history model, per target), `artifacts/series_sample.json`, `artifacts/results.json`.

**Fit cost (Measured):** 4-10 s per forest on 336,000 training rows; whole benchmark (7 forests, ablations, bootstrap, fleet evaluation) ~69 s wall on 1 vCPU.

## 3.2 Serving request lifecycle

### `POST /v1/forecast`

Request schema:

```json
{ "target": "cpu|mem",
  "items": [ { "ts": "2026-02-10T14:00:00", "tier": "serving", "region": "us",
               "n_shards": 20, "replicas": 3, "fanout": 6,
               "history": [ ...24..168 hourly observations ending at the forecast origin... ] } ] }
```

Lifecycle:

1. **Middleware** assigns/propagates `x-request-id`, times the request, increments `capfc_requests_total{endpoint,status}`, observes `capfc_request_latency_seconds{endpoint}`, emits one JSON log line (`rid, path, status, ms`), and converts unhandled exceptions to 500 `{"detail":"internal error"}`.
2. **Schema validation** (pydantic): `target` enum, 1 to 5,000 items. Violations -> 422.
3. **Semantic validation** (`ForecastService.validate`): `tier` in `TIERS`, `region` in `REGIONS`, `n_shards/replicas/fanout` finite and > 0, `ts` parseable, `history` finite and > 0. `ValueError` -> HTTP 422.
4. **Feature construction** (`_frame` + `design_matrix`): items with `len(history) >= 24` get `lag_h_log`, `hist_mean_log`, `hist_std_log`; others have NaN history and are routed to the fallback.
5. **Routing:** `primary` model for items with history, `fallback` for the rest.
6. **Prediction:** RF predicts `log(y)`; `exp()` gives the point; calibrator multiplies by `exp(q_l[tier])` for p90/p99.
7. **Guard:** `out_of_range` = true if `log_shards`, `fanout`, `replicas`, `hist_mean_log` or `lag_h_log` lies outside the training min/max (RF cannot extrapolate beyond its training range).
8. **Metrics:** `capfc_forecasts_total{target,model}` incremented per item.

Response:

```json
{ "target": "cpu", "horizon_h": 24,
  "forecasts": [ { "point": 31.2, "p90": 44.8, "p99": 65.4, "model": "primary|fallback", "out_of_range": false } ] }
```

Invariant: `point <= p90 <= p99` (conformal quantiles are monotone in level).

### `POST /v1/plan`

Same request body. Computes per-item forecasts, then for `n_draws = 2000` draws samples each entity's residual from its tier's retained sample, sums `point * exp(residual)` across entities, and returns:

```json
{ "n_entities": 20, "sum_point": 0, "mc_p50": 0, "mc_p90": 0, "mc_p99": 0,
  "sum_of_p99_conservative": 0,
  "assumption": "independent per-entity residuals; correlated load shocks make mc_p99 optimistic" }
```

Ordering invariant: `mc_p50 <= mc_p99 <= sum_of_p99_conservative`.

### `POST /v1/feedback` (actuals arriving after the forecast)

```json
{ "event_id": "...", "target": "cpu|mem", "actual": 12.3, "p90": 14.0, "p99": 18.0 }
```

1. Validate `actual` finite and > 0 (else 422).
2. `CoverageMonitor.add`: if `event_id` already seen -> no-op, `accepted=false` (idempotent); else record `(actual <= p90, actual <= p99)` in a 500-slot window per target and evict the oldest dedup id beyond 10,000.
3. Return `{accepted, n, cov90, cov99, alarm}`; `alarm = (n >= 50) and (cov90 < 0.80 or cov99 < 0.95)`.
4. Update counters `capfc_feedback_observations_total`, `capfc_feedback_covered_total{level}` (accepted events only) and gauges `capfc_rolling_coverage{target,level}`, `capfc_coverage_alarm{target}`.

### Other endpoints

`GET /health` -> `{"status": "ok|degraded", "model": "<slot:path>"}`; `GET /metrics` (Prometheus text); `GET /v1/dashboard/results` and `/v1/dashboard/series` (serve the JSON artifacts; 404 if absent); `/` serves the built dashboard when `dashboard/dist` exists.

## 3.3 State transitions

| Object | States / transitions |
|---|---|
| Model artifact | `candidate` (Airflow train output) -> `gated` (passes accuracy and coverage checks) -> `published` (old `model.joblib` copied to `model.prev.joblib`; new file placed with atomic rename) -> `serving`; on failure `previous` is loaded |
| Service model slot | `current` -> (corrupt) -> `previous` -> (corrupt) -> startup error -> API `degraded`, `/v1/*` returns 503 |
| Forecast item | `validated` -> `primary` or `fallback` -> `flagged out_of_range` (informational) |
| Coverage monitor | `warming` (n < 50) -> `healthy` -> `alarm` (below floors) -> `healthy` once the 500-window recovers |
| Feedback event | `new` -> `counted` ; repeat delivery -> `duplicate (ignored)` |

## 3.4 Fallback and recovery paths (with thresholds)

| Condition | Behaviour | Threshold / target |
|---|---|---|
| History missing or < 24 points | Fallback model serves; response `model:"fallback"` | `FallbackModelDominant` ticket if > 20% of forecasts for 30 min; fallback costs ~0-10% MdAPE (measured memory: 7.1% vs 6.3%; CPU: no loss) |
| Corrupt current artifact | Load `model.prev.joblib`, log error | Recovery at startup, no operator action; target < 1 s added start time |
| Both artifacts corrupt | Refuse to start; `/health` = degraded; 503 | Page on 5xx > 2% for 10 min; rollback < 5 min |
| Invalid input (unknown tier/region, non-positive/NaN, bad timestamp) | Reject with 422, no partial processing | Expected < 0.5% of traffic (Typical baseline); sustained spikes indicate a misbehaving caller |
| Duplicate feedback events | Counted once | At-least-once safe; dedup window 10,000 |
| Demand regime shift | Rolling coverage falls; alarm; recalibrate via retrain DAG | Fault test (Measured): +60% shift over 300 observations -> p90 coverage 0.42, alarm true; alert after 30 min sustained |
| Entity outside training range | `out_of_range: true`; forecast should not be used for planning | Typical operating policy: route those entities to manual/rule-based planning |
| Retrain candidate fails gate | Publish skipped; previous model keeps serving | Gate: gain >= 5%, coverage within 3 pts |
| Airflow task failure | 2 retries, 5 min apart | DAG success >= 99% (Target) |
| Cloud Run instance failure | Platform restarts; stateless; coverage window rebuilds from new feedback | Rolling window refills after ~50 observations |

---

# 4. Build, Integration & Operational Flow

## 4.1 How the project was constructed

1. **Data and features first.** The synthetic generator defines the ground-truth structure (seasonality by tier/region, noise, shocks); `features.py` encodes leakage-safe history; a unit test recomputes a history feature by hand to guarantee no look-ahead.
2. **Model and calibration.** `CapacityModel` wraps the forest; `LogResidualCalibrator` adds conformal buffers; `metrics.py` supplies MdAPE/coverage/bootstrap. A unit test verifies conformal coverage on i.i.d. lognormal data (within 1 point of nominal at both levels).
3. **Pipeline and benchmark.** `pipeline.py` standardizes prepare/split/fit; `scripts/benchmark.py` runs baselines, ablations, fleet analysis, writes metrics, the model bundle and dashboard series.
4. **Serving core, then API.** `ForecastService` (validation, routing, plan, feedback, monitor) is built and tested independent of FastAPI; `api.py` adds schemas, middleware, metrics and static hosting.
5. **Fault injection.** `scripts/fault_inject.py` drives the serving core through 14 scenarios and writes `docs/FAULTS.md`. It surfaced the extrapolation weakness, which led to the `out_of_range` guard in `CapacityModel.fit` / `forecast`.
6. **Operations layer.** Docker, compose, Prometheus rules, Grafana provisioning, Cloud Run script, Airflow DAG, CI/CD, runbook.
7. **Dashboard.** React + D3 reads the two dashboard endpoints and renders forecast vs actual, p90/p99 bands, last-run baseline, p99 misses and a what-if provisioning line.

## 4.2 Repository layout

```
capacity-forecast/
  src/capfc/            constants, data, features, calibration, model, pipeline, metrics, service, api, logging_setup, spark_features
  scripts/              benchmark.py, fault_inject.py
  tests/                test_core.py (13), test_support.py (12: client, ingest, gate, config), test_api.py (4, require FastAPI)
  airflow/dags/         capacity_retrain.py
  dashboard/            package.json, vite.config.js, src/{main,App,Chart}.jsx, style.css
  deploy/               cloudrun.sh, prometheus.yml, alerts.yml, grafana/{provisioning,dashboards/capfc.json}
  docs/                 RUNBOOK.md, FAULTS.md, WRITEUP.md
  results/ artifacts/   benchmark outputs; model + dashboard data
  Dockerfile, docker-compose.yml, Makefile, pyproject.toml, requirements*.txt, CHANGELOG.md
  .github/workflows/    ci.yml, deploy.yml
```

## 4.3 Runtime walkthroughs

**Local reproduction**

```bash
make install            # pip install -r requirements-dev.txt && pip install -e .
make test               # unit tests (core + API)
make benchmark          # python scripts/benchmark.py --entities 1000 --days 36 --trees 40
make faults             # fault injection -> docs/FAULTS.md
make serve              # uvicorn capfc.api:app --port 8080   (OpenAPI at /docs)
make dashboard          # npm install && vite build -> dashboard/dist (served at /)
docker compose up --build   # api :8080, prometheus :9090, grafana :3000 (anonymous viewer)
```

**Example request**

```bash
curl -s localhost:8080/v1/forecast -H 'content-type: application/json' -d '{"target":"cpu","items":[
 {"ts":"2026-02-10T14:00:00","tier":"serving","region":"us","n_shards":20,"replicas":3,"fanout":6,
  "history":[30,31,29,32,30,31,29,32,30,31,29,32,30,31,29,32,30,31,29,32,30,31,29,32]}]}'
```

**Daily retrain (Airflow `capacity_retrain`, cron `0 3 * * *`, `catchup=False`, retries 2 / 5 min)**

`ingest` (export entity-hour rows from BigQuery/GCS to parquet; reference implementation generates 1,000 entities x 36 days) -> `train` (runs `scripts/benchmark.py --no-ablation` to a candidate directory) -> `gate` (per target: MdAPE reduction >= 0.05; p90 within 0.90 +/- 0.03; p99 within 0.99 +/- 0.03; assertion failure stops the DAG) -> `publish` (copy current to `model.prev.joblib`; copy candidate to `model.joblib.tmp`; atomic `replace`; refresh `results.json`, `series_sample.json`).

For fleets beyond pandas scale (100M+ rows), `spark_features.build` computes `lag_h_log`, `hist_mean_log`, `hist_std_log` with window functions (`lag`, `rowsBetween(-167, 0)`, `stddev_samp`, 24-observation minimum) matching the pandas definitions; `check_parity` asserts equality within 1e-6.

**Container and deploy**

- `Dockerfile`: stage 1 `node:20-slim` builds the dashboard; stage 2 `python:3.11-slim` installs requirements, installs the package, copies `artifacts/` and the built UI, runs as non-root user `app`, `HEALTHCHECK` hits `/health` every 30 s, `CMD uvicorn capfc.api:app --host 0.0.0.0 --port ${PORT}`.
- `deploy/cloudrun.sh`: ensure Artifact Registry repo -> `gcloud builds submit` (image tagged with git short SHA) -> `gcloud run deploy` (2 vCPU, 2 GiB, min 0 / max 5, concurrency 40, port 8080) -> print service URL.
- `deploy.yml`: on `v*` tags, regenerate the model, authenticate through Workload Identity Federation (secrets `GCP_WIF_PROVIDER`, `GCP_SA`, `GCP_PROJECT`), run the deploy script.

**CI (`ci.yml`)**: `test` job (ruff, pytest, smoke benchmark with 60 entities / 8 trees, fault injection, regression gate: MdAPE gain > 3% per target, p90 coverage within 5 pts of 0.90, p99 coverage > 0.96); `docker` job (build image, run container, `curl /health` and `/metrics`); `dashboard` job (`npm install && npm run build`).

## 4.4 Observability

**Prometheus metrics**

| Metric | Type | Labels | Use |
|---|---|---|---|
| `capfc_requests_total` | counter | endpoint, status | error rate, throughput |
| `capfc_request_latency_seconds` | histogram (5 ms to 2.5 s buckets) | endpoint | latency percentiles |
| `capfc_forecasts_total` | counter | target, model | primary vs fallback mix |
| `capfc_feedback_observations_total` | counter | target | feedback liveness |
| `capfc_feedback_covered_total` | counter | target, level | cumulative coverage |
| `capfc_rolling_coverage` | gauge | target, level | live empirical coverage (target 0.90 / 0.99) |
| `capfc_coverage_alarm` | gauge | target | 1 when below floors |
| `capfc_model_info` | gauge | version | loaded model identity |

**Alert rules (`deploy/alerts.yml`)**

| Alert | Expression (summary) | For | Severity |
|---|---|---|---|
| CoverageDriftP90 | rolling p90 coverage < 0.80 | 30 m | page |
| CoverageDriftP99 | rolling p99 coverage < 0.95 | 30 m | page |
| HighErrorRate | 5xx / total > 2% (5 m rate) | 10 m | page |
| HighLatencyP99 | p99 request latency > 1 s | 10 m | ticket |
| FallbackModelDominant | fallback share of forecasts > 20% | 30 m | ticket |

Each alert links to a runbook section. Grafana (`capfc.json`, 30 s refresh) shows rolling coverage by target/level, coverage alarm, request rate by status, p99 latency, forecasts by model, and feedback rate.

**Logs.** One JSON object per line on stdout: `ts, level, logger, msg` plus context (`rid, path, status, ms`, model load `slot`/`path`, errors with `err`). `x-request-id` is accepted or generated and returned in the response header for correlation.

**Runbook summary (`docs/RUNBOOK.md`).** Coverage drift: check which target, confirm feedback liveness, check fallback share, apply manual headroom (sum-of-p99) during a real shift, trigger retrain/recalibration; High error rate: read ERROR logs, 503 means both artifacts unusable -> shift Cloud Run traffic to the previous revision, 422 spikes identify the caller by request id; Latency: batch size and CPU throttling; Fallback rate: history feed broken; Bad retrain: gate prevents publish, rollback by copying `model.prev.joblib`. Known non-paging behaviours: `out_of_range` forecasts and optimistic MC fleet p99 under correlated shocks.

## 4.5 Test and fault-injection coverage

**Unit tests (25 core/support + 4 API).** Support tests cover the retrying client (retry, give-up, no retry on 4xx, retry budget, backoff bound), ingest (dense check, gap fill/drop, schema errors, unknown sources), gate and config parsing. Generator shape/positivity/determinism; no-leakage history check; design matrix has no NaN; conformal coverage on i.i.d. data (within 1 point at 0.9 and 0.99); finite-sample quantile; MdAPE; forecast ordering (`point <= p90 <= p99`); fallback routing; validation rejection; `out_of_range` flag; plan ordering; feedback idempotency and alarm. API tests cover `/health`, `/metrics`, `/v1/forecast`, 422 on bad input and feedback de-duplication.

**Fault injection (14 scenarios, all handled as designed):**

| Fault | Observed behaviour |
|---|---|
| Corrupt current model artifact | Loads previous artifact |
| All artifacts corrupt | Refuses to start; API 503 |
| No history / only 10 history points | Fallback model (e.g. p99 65.4) |
| NaN history, negative history, unknown tier, zero shards, garbage timestamp | Rejected (422) |
| 5x duplicate feedback event | Counted once (n = 1) |
| Healthy feedback stream (300 obs) | No alarm |
| Demand shift +60% (300 obs) | p90 coverage 0.42, p99 coverage 0.98, alarm fires |
| Unseen scale (100k shards, history 5e5) | Forecast 567, p99 1065, `out_of_range = true` |
| In-distribution request | `out_of_range = false` |

## 4.6 Production operating benchmarks (summary)

| Area | Measured in this project | Target / typical production baseline |
|---|---|---|
| Forecast accuracy (CPU MdAPE) | 17.6% (24.2% below last-run) | Beat last-run baseline by >= 5% (gate); 15-25% MdAPE typical for 24h-ahead infrastructure demand |
| Memory MdAPE | 6.3% (11.5% below last-run) | < 10% typical for memory demand |
| Empirical coverage | p90 89.5%, p99 99.0% (CPU); 89.9% / 99.0% (memory) | Within +/- 3 pts of nominal (gate); +/- 5 pts live before page |
| Worst-tier p99 coverage | 98.8% | >= 97% |
| Median p99 buffer (prov/actual) | 1.93x CPU, 1.24x memory | Lower is better at equal coverage; vs last-run 2.08x / 1.28x |
| Inference throughput | ~6-7 ms per 1,000 rows (p50) | p95 API latency < 100 ms |
| Training time | 4-10 s per forest; ~69 s end-to-end for 864K records | < 15 min daily retrain at 1M rows (Typical baseline) |
| Model size | ~22 MB (4 forests) | < 100 MB for fast cold starts |
| Availability | stateless, horizontally scalable | 99.9% monthly |
| Retrain cadence | daily | daily to weekly; recalibration whenever live coverage alarms |

**Operating limits to keep in mind when answering questions about the system:** forecasts are conditional on the history supplied by the caller; the RF does not extrapolate beyond its training range (hence `out_of_range`); conformal coverage is marginal and assumes the calibration window resembles the serving window (hence live monitoring and daily recalibration); per-entity buffers must not be summed or independently simulated for fleet totals without accounting for shared shocks (hence the three fleet methods); the benchmark data comes from the controlled synthetic generator described in 3.1, so absolute accuracy values describe that generator.
