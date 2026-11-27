# Write-up: calibrated capacity buffers for demand forecasting

**Question.** Does a log-target Random Forest with conformal buffers beat planning from the last observed run, and are
the p90/p99 buffers honest?

**Setup.** 1000 synthetic entities x 36 days hourly = 864,000 records (4 workload tiers, 4 regions).
24h-ahead forecasts. Chronological split after an 8-day warm-up: 14 days train / 6 days calibration / 8 days test
(336,000 / 144,000 / 192,000 rows). Metrics: MdAPE; empirical coverage of p90/p99 buffers; median provisioned/actual and idle capacity as cost.
Baselines receive the *same* conformal calibration so differences reflect point-forecast quality, not buffer tuning.

**Findings.**
1. CPU MdAPE 17.6% vs 23.2% (last-run) and 20.7% (seasonal naive); memory 6.3% vs 7.1%.
2. Coverage tracks nominal (89.5% / 99.0% CPU; 89.9% / 99.0% memory). The last-run baseline's buffers fall short on the test window (84.9% / 97.5%).
3. Per-tier (Mondrian) calibration fixes worst-tier coverage (98.8% vs 97.3%) and is tighter.
4. Negative/neutral result: history features do not improve CPU here; they improve memory.
5. Per-entity buffers do not compose: independent-residual Monte Carlo gives 82.3% p99 fleet coverage because shocks are shared.

**Threats to validity.** Synthetic data; one seed; marginal (not conditional) conformal guarantee; short fleet calibration window.

**Method references.** Conformal prediction: Vovk et al. (2005); split/inductive conformal: Papadopoulos et al. (2002); Mondrian conformal: Vovk et al. (2003);
Random Forests: Breiman (2001). Cluster-bootstrap: Cameron, Gelbach & Miller (2008). Verify citations before publication.
