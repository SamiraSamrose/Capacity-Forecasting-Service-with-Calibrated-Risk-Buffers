# On-call runbook

Dashboards: Grafana "Capacity Forecasting Service". Logs: JSON on stdout (`rid` = request id, also returned as `x-request-id`).

## Coverage drift
**Alert:** `CoverageDriftP90` (<80% for 30m) or `CoverageDriftP99` (<95%). Means actual demand is exceeding our buffers more often than promised. Capacity may be under-provisioned.
1. Check `capfc_rolling_coverage` by target. Only one target? -> upstream issue with that metric's feed. Both? -> real demand shift.
2. Is `capfc_feedback_observations_total` still increasing? If not, the alarm is stale; fix the feedback pipeline first.
3. Check forecasts served by `model="fallback"`: a jump means history feed broke and the less-accurate model is in use.
4. Real shift (launch, migration): tell capacity planners to use sum-of-p99 / manual headroom now; trigger `capacity_retrain` DAG (it recalibrates on the latest window).
5. Do **not** widen buffers by hand without recording it in the incident; the fix is recalibration.

## High error rate
1. `gcloud run services logs read capfc --limit 100` and filter `level=ERROR`; group by `path`.
2. 503 on `/v1/*` + `/health` = `degraded`: model artifact missing/corrupt on both slots. Redeploy the previous image tag (`gcloud run services update-traffic capfc --to-revisions=<prev>=100`).
3. 504 spike: requests exceeded `REQUEST_TIMEOUT_S` (default 5 s). Check batch sizes and `/v1/plan` entity counts, CPU throttling, then raise instances.
4. 422 spike: a caller is sending bad input (unknown tier/region, non-positive values). Identify caller by `rid`; not a service fault.

## Configuration
All thresholds are env vars (see `.env.example`); change them via Cloud Run `--set-env-vars`, not code.

## Latency
Expected: ~7 ms per 1000 rows model time on 1 vCPU. `/v1/plan` is O(entities x 2000 draws): >5000 entities is rejected by the schema. If p99 >1s, check batch sizes in logs, then Cloud Run CPU throttling / min-instances.

## Fallback rate
`FallbackModelDominant`: callers are not sending >=24 hourly `history` points. Check the metrics exporter that builds history; fallback forecasts are ~5-10% less accurate on memory.

## Bad retrain
The Airflow gate blocks publication if MdAPE gain <5% vs last-run or coverage is >3 pts off nominal. To roll back a published model: copy `artifacts/model.prev.joblib` over `model.joblib` and restart.

## Known limits (do not page for these)
- `out_of_range=true` forecasts (new scale outside training range) are untrustworthy by design; plan those manually.
- `/v1/plan` Monte-Carlo p99 assumes independence and under-covers under correlated shocks; use `sum_of_p99_conservative` for safety-critical decisions.
