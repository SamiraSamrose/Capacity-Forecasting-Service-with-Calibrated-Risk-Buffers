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

**MdAPE reduction vs last-run baseline: 11.5%** (95% entity-cluster bootstrap CI 10.9% to 12.1%). p99 buffer cost reduction at matched calibration: 2.7%; p99 idle-capacity reduction: 16.2%. Inference p50: 7 ms / 1000 rows.
