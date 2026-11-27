# Changelog
Format: Keep a Changelog. Versions are git tags (`v0.1.0` triggers the Cloud Run deploy workflow).

## [0.2.0] - 2026-11-25
### Added
- `capfc.config.Settings`: every runtime option from environment variables (`.env.example`).
- `capfc.ingest`: schema validation, dense hourly-grid enforcement (`assert_dense`, `ensure_dense`), BigQuery/GCS/parquet loaders, GCS artifact upload.
- `capfc.client.CapfcClient`: stdlib client with 3 s timeout, 3 retries, exponential backoff + full jitter, 10% retry budget.
- `capfc.pipeline.evaluate_gate`: unit-tested publication gate shared with the Airflow DAG.
- Server-side request timeout (504, `REQUEST_TIMEOUT_S`), thread-safe `CoverageMonitor`, `scripts/benchmark.py --input`.
- Airflow DAG: real ingest from configured source, `AirflowFailException` on gate failure, DAG/task timeouts, optional GCS mirror.
- `requirements-gcp.txt`, `.env.example`, 12 new unit tests (client, ingest, gate, config).
### Changed
- `pipeline.prepare` rejects non-dense input; Cloud Run deploy sets request timeout and env vars.

## [0.1.0] - 2026-11-24
### Added
- Synthetic fleet generator (heavy-tailed multiplicative noise, tier/region seasonality, level shifts, correlated regional shocks).
- Leakage-safe feature pipeline (shared train/serve `design_matrix`), PySpark port for large fleets.
- Log-target Random Forest + Mondrian split-conformal p90/p99 buffers.
- Benchmark script: last-run and seasonal-naive baselines, ablations, cluster-bootstrap CI, fleet-level buffers.
- FastAPI service (`/v1/forecast`, `/v1/plan`, `/v1/feedback`), Prometheus metrics, JSON logs, rolling-coverage alarm.
- React + D3 planning dashboard; Grafana dashboard + Prometheus alert rules.
- Airflow retrain DAG with evaluation gate and last-known-good model retention.
- Fault-injection script, runbook, CI (tests, smoke benchmark, regression gate, Docker, dashboard build), Cloud Run deploy workflow.
### Fixed
- `out_of_range` flag added after fault injection showed the forest silently under-forecasting unseen scales (100k shards -> 567 cores).
### Known issues
- On CPU the no-history model slightly beats the full model (see README results); primary/fallback roles should become config.
