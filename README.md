# Capacity Forecasting Service with Calibrated Risk Buffers

Infrastructure teams over- or under-provision because they plan from last-run baselines. This project predicts
compute and memory demand 24h ahead from temporal, topology and recent-history features with a **log-target Random
Forest**, then turns the point forecast into **calibrated p90/p99 buffers** (split-conformal, per workload tier) that can be
checked against **empirical coverage**. A FastAPI service, Prometheus/Grafana monitoring, an Airflow retrain DAG and a
React + D3 planning dashboard sit on top.

> **Headline (held-out, 864,000 records):** CPU MdAPE **24.2% lower** than the last-run baseline
> (95% CI 23.6% to 24.7%); p90/p99 empirical coverage **89.5% / 99.0%**;
> memory MdAPE 11.5% lower. All data is **synthetic** (see "Limits of the evidence").

## Verification status (read this first)
| Item | Status |
|---|---|
| Data generator, features, model, calibration, metrics, service core, fault injection, 25 unit tests (core, client, ingest, gate, config; +4 API tests that run when FastAPI is installed) | **Run here**, results below |
| Benchmark at 864,000 records | **Run here** (`make benchmark`, ~70 s on 1 vCPU) |
| FastAPI app, API tests, Docker build, docker-compose, Prometheus/Grafana configs | Written, **not executed** in the authoring sandbox (no package index / Docker). CI runs them. |
| React/D3 dashboard build | Written, **not built** (no npm registry). `npm run build` in CI. |
| Airflow DAG, PySpark feature port | Written, **not executed** (no Airflow/Spark runtime). Spark has a parity check helper. |
| Live Cloud Run deployment / public URL | **Not done**: needs your GCP project. `deploy/cloudrun.sh` + `deploy.yml` do it on a `v*` tag. |

## Architecture
```mermaid
flowchart LR
  subgraph Batch["Airflow (daily)"]
    I[Ingest events\nBigQuery/GCS] --> F[Features\npandas or PySpark] --> T[Train RF log-target\n+ conformal calibration] --> G{Eval gate\nMdAPE gain >=5%\ncoverage within 3pts}
  end
  G -- pass --> A[(artifacts/model.joblib\n+ model.prev.joblib)]
  A --> S[FastAPI on Cloud Run\n/v1/forecast /v1/plan /v1/feedback]
  S --> D[React + D3 dashboard]
  S -- /metrics --> P[Prometheus] --> GR[Grafana + alerts]
  AC[Actuals feed] -- /v1/feedback --> S
  S -. rolling coverage alarm .-> P
```

## Quickstart
```bash
make install && make test          # unit tests
make benchmark                     # regenerates results/ and artifacts/ (model, series, results.json)
make faults                        # fault injection -> docs/FAULTS.md
make serve                         # API on :8080  (docs at /docs)
make dashboard                     # builds dashboard/dist, served by the API at /
docker compose up --build          # API + Prometheus :9090 + Grafana :3000
PROJECT_ID=my-proj ./deploy/cloudrun.sh   # Cloud Run
```
```bash
curl -s localhost:8080/v1/forecast -H 'content-type: application/json' -d '{"target":"cpu","items":[
 {"ts":"2026-02-10T14:00:00","tier":"serving","region":"us","n_shards":20,"replicas":3,"fanout":6,"history":[30,31,29,32,30,31,29,32,30,31,29,32,30,31,29,32,30,31,29,32,30,31,29,32]}]}'
```

## Results
Reproduce with `python scripts/benchmark.py --entities 1000 --days 36 --trees 40`. Numbers are from `results/results.json`.

**Scale:** 864,000 raw (entity, hour) records (1000 entities x 36 days); 672,000 modeled rows after warm-up; train/cal/test = 336,000/144,000/192,000 (chronological split); 24h-ahead forecasts; 40 trees.

### CPU: held-out test

| Model | MdAPE | MAPE | p90 cov | p99 cov | min-tier p99 cov | p99 buffer (median prov/actual) | p99 idle capacity |
|---|---|---|---|---|---|---|---|
| baseline_last_run | 23.2% | 31.6% | 84.9% | 97.5% | 95.3% | 2.08x | 178.3% |
| baseline_seasonal_naive_7d | 20.7% | 28.7% | 90.2% | 99.0% | 99.0% | 2.15x | 171.3% |
| full | 17.6% | 23.9% | 89.5% | 99.0% | 98.8% | 1.93x | 117.8% |
| no_history(fallback) | 17.2% | 22.8% | 90.3% | 99.0% | 99.0% | 1.91x | 103.3% |
| no_log_transform | 18.1% | 26.1% | 89.7% | 99.0% | 98.9% | 1.93x | 117.9% |
| no_temporal | 20.3% | 27.5% | 86.4% | 98.1% | 96.6% | 1.95x | 130.0% |
| no_topology | 18.2% | 24.9% | 89.3% | 98.9% | 98.7% | 1.96x | 125.1% |
| full_global_calibration | 17.6% | 23.9% | 89.6% | 99.0% | 97.3% | 2.32x | 115.3% |

**MdAPE reduction vs last-run baseline: 24.2%** (95% entity-cluster bootstrap CI 23.6% to 24.7%). p99 buffer cost reduction at matched calibration: 7.1%; p99 idle-capacity reduction: 33.9%. Inference p50: 7 ms / 1000 rows.

Fleet-total (all entities, per hour) buffers:

| Method | p90 cov | p99 cov | p99 prov/actual |
|---|---|---|---|
| sum_of_quantiles | 100.0% | 100.0% | 2.176x |
| independent_mc | 60.9% | 82.3% | 1.043x |
| fleet_conformal | 93.8% | 100.0% | 1.123x |

### MEM: held-out test

| Model | MdAPE | MAPE | p90 cov | p99 cov | min-tier p99 cov | p99 buffer (median prov/actual) | p99 idle capacity |
|---|---|---|---|---|---|---|---|
| baseline_last_run | 7.1% | 8.9% | 89.9% | 99.0% | 98.9% | 1.28x | 30.2% |
| baseline_seasonal_naive_7d | 8.0% | 9.9% | 89.6% | 99.0% | 98.7% | 1.32x | 34.3% |
| full | 6.3% | 7.9% | 89.9% | 99.0% | 98.9% | 1.24x | 25.3% |
| no_history(fallback) | 7.1% | 8.8% | 89.2% | 98.7% | 98.2% | 1.28x | 28.0% |
| full_global_calibration | 6.3% | 7.9% | 89.8% | 98.9% | 96.4% | 1.28x | 27.5% |

**MdAPE reduction vs last-run baseline: 11.5%** (95% entity-cluster bootstrap CI 10.9% to 12.1%). p99 buffer cost reduction at matched calibration: 2.7%; p99 idle-capacity reduction: 16.2%. Inference p50: 6 ms / 1000 rows.


### How to read the ablations
* **Log transform helps tails more than the median:** MdAPE 17.6% vs 18.1% without it; MAPE 23.9% vs 26.1%.
* **Temporal features matter most for CPU** (MdAPE 20.3% without them, and p90 coverage drops to 86.4%).
* **Mondrian (per-tier) calibration** keeps the worst tier at 98.8% p99 coverage versus 97.3% with one global buffer, *and* needs a 1.93x vs 2.32x median buffer.
* **History features are not a free win.** They help memory (6.3% vs 7.1% MdAPE) but on CPU the no-history model is slightly *better* (17.2% vs 17.6%). In this generator the entity-level signal is mostly captured by topology and noise is AR(1)-short, so extra noisy features dilute the forest. Not hidden; it is on the roadmap below.
* **The baseline's buffers do not hold.** Calibrated on the same window with the same method, the last-run baseline reaches only 84.9% / 97.5% on the test window (nominal 90/99), because its error distribution drifts; the model stays at nominal.
* **Fleet totals need their own calibration.** Treating per-entity residuals as independent gives only 82.3% p99 coverage on hourly fleet totals (regional shocks correlate entities). Summing per-entity p99s is safe (2.18x provisioned/actual, i.e. very wasteful); calibrating the fleet ratio directly gives 100.0% at 1.12x. With only 144 calibration hours, "p99" there is the calibration maximum, so treat it as a conservative bound, not a tuned quantile.

## Design decisions (and rejected alternatives)
| Decision | Why | Rejected |
|---|---|---|
| Random Forest on `log(y)` | Demand is multiplicative and heavy-tailed; log makes errors relative, matches MdAPE, and stabilises splits. | Raw-target RF (worse tails, see ablation); gradient boosting (more tuning surface; RF is the method this project reproduces; YDF is a drop-in alternative). |
| Split-conformal on log-ratio residuals | Distribution-free finite-sample coverage under exchangeability; one code path for p90 and p99; scale-free. | RF quantile regression / quantile forests (leaf-sample quantiles under-cover at p99 with min_samples_leaf>1); Gaussian intervals (tails are not Gaussian). |
| Mondrian by tier | Noise differs 3x between tiers; global buffers over-cover calm tiers and under-cover volatile ones. | One global quantile (ablation row). |
| Chronological split, calibrate on the period right before test | Random splits leak autocorrelation and overstate coverage. | K-fold CV. |
| Same `design_matrix` in train and serve | Removes train/serve skew; unit test asserts no look-ahead in history features. | Separate serving feature code. |
| Fallback model (no history) | Missing/short history must degrade gracefully, not fail. | Return 5xx; impute history with zeros. |
| Feedback endpoint + rolling coverage alarm | Coverage is the product; it must be monitored in production, not only offline. | Alert only on latency/errors. |
| Model baked into the image, previous model kept | Immutable deploys, instant rollback, startup fallback. | Fetch model from GCS at startup (extra failure mode). |
| Synthetic data generator | Lets us control and publish a reproducible benchmark with known ground truth. | Scraping a public cluster trace (see next steps; the Google/Alibaba traces are the right follow-up). |

## Failure modes
| Failure | Behaviour / mitigation |
|---|---|
| Demand regime shifts (launch, migration) | Coverage drops; rolling-coverage alarm fires (fault test: +60% shift -> p90 coverage 42%, alarm on). Recalibrate via DAG. |
| Unseen scale (RF cannot extrapolate) | Forecast **silently flattens**; response sets `out_of_range=true`. Plan such entities manually. |
| Correlated shocks across entities | `/v1/plan` Monte-Carlo p99 under-covers (82.3% in benchmark); use `sum_of_p99_conservative` or fleet-level calibration. |
| History feed breaks | Fallback model serves; `FallbackModelDominant` alert. |
| Bad retrain | Airflow evaluation gate blocks publish; previous model retained. |
| Corrupt artifact | Falls back to last-known-good; if both bad, `/health` degraded and 503s (never serves garbage). |
| Duplicate feedback delivery | Idempotent on `event_id`. |
| Exchangeability violated (trend) | Split-conformal guarantees are marginal and assume stationarity; coverage was within ~0.5 pt here but can drift, hence monitoring. |

## Fault-injection results
See [docs/FAULTS.md](docs/FAULTS.md) (generated by `scripts/fault_inject.py`; 14/14 scenarios pass). This project has no Kafka/Paxos component, so the faults target what exists here: artifact corruption, missing/poisoned inputs, duplicate events, drift and out-of-range scale.

## Production signals
Structured JSON logs with request ids; Prometheus metrics (requests, latency histogram, forecasts by model, feedback, rolling coverage, alarm);
Grafana dashboard (`deploy/grafana`); 5 alert rules (`deploy/alerts.yml`) each linking to a runbook section; 25 unit tests + 4 API tests (CI);
CI with lint, tests, smoke benchmark, a **benchmark regression gate** (MdAPE gain and coverage), Docker build + health check, dashboard build; tag-triggered Cloud Run deploy;
[on-call runbook](docs/RUNBOOK.md).

## Configuration
All settings are environment variables with defaults (see `.env.example`): serving (`ARTIFACT_DIR`, `DASHBOARD_DIST`, `LOG_LEVEL`, `PORT`,
`REQUEST_TIMEOUT_S`=5 -> 504 on expiry, `MAX_ITEMS`, `CORS_ORIGINS`, `PLAN_DRAWS`), coverage monitor (`MONITOR_*`), retrain gate (`GATE_MIN_GAIN`, `GATE_TOL`),
and optional GCP integrations (`CAPFC_RAW_INPUT` = `synthetic | parquet:<path|gs://> | bigquery[:<table>]`, `CAPFC_BQ_TABLE`, `CAPFC_BQ_PROJECT`,
`CAPFC_GCS_BUCKET`, `GOOGLE_APPLICATION_CREDENTIALS`). `pip install -r requirements-gcp.txt` enables BigQuery/GCS.
`scripts/benchmark.py --input <source>` trains from any source; ingest enforces a dense hourly grid (gaps <= 3 h interpolated, longer gaps dropped).

## Repository layout
```
src/capfc/        constants, config, data, ingest, features, calibration, model, pipeline, metrics, service (serving core),
                  api, client (retrying SDK), logging_setup, spark_features
scripts/          benchmark.py (reproducible), fault_inject.py
airflow/dags/     capacity_retrain.py        dashboard/  React + D3       deploy/  Cloud Run, Prometheus, Grafana
tests/            unit + API tests           docs/       RUNBOOK, FAULTS, WRITEUP       artifacts/  model + dashboard data
```

## Results summary
**Problem:** planning capacity from last-run values wastes spend and misses peaks, with no statement of how likely a shortfall is.
**Approach:** log-target Random Forest on temporal, topology and leakage-safe history features; per-tier split-conformal p90/p99 buffers; evaluation by MdAPE and empirical coverage on a chronological held-out window against last-run and seasonal-naive baselines.
**Architecture:** Airflow retrain with an evaluation gate -> versioned model artifact -> FastAPI on Cloud Run -> React/D3 dashboard; Prometheus/Grafana track latency, errors and live rolling coverage fed by an actuals endpoint.
**Headline metric:** CPU MdAPE 24.2% lower than last-run on 864,000 synthetic records (CI 23.6% to 24.7%), with 89.5% / 99.0% p90/p99 coverage and 33.9% less p99 idle capacity.