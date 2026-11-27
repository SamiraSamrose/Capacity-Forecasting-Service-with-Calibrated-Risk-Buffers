"""PySpark port of capfc.features.add_history for fleets too large for pandas (100M+ rows).
Same definitions: history at row t uses only y[<= t - horizon]; window 168h, min 24 obs.
Not exercised in CI (needs a Spark runtime); compare against the pandas path with `check_parity`.
"""


def build(spark, df, target_col="cpu_cores", horizon=24, window=168, min_periods=24):
    from pyspark.sql import Window, functions as F
    w = Window.partitionBy("entity_id").orderBy("ts")
    d = df.withColumn("ly", F.log(F.col(target_col)))
    d = d.withColumn("lag_h_log", F.lag("ly", horizon).over(w))
    wr = w.rowsBetween(-(window - 1), 0)
    d = d.withColumn("_n", F.count("lag_h_log").over(wr))
    d = d.withColumn("hist_mean_log", F.when(F.col("_n") >= min_periods, F.avg("lag_h_log").over(wr)))
    d = d.withColumn("hist_std_log", F.when(F.col("_n") >= min_periods, F.stddev_samp("lag_h_log").over(wr)))
    return d.drop("ly", "_n")


def check_parity(spark, pdf, atol=1e-6):
    import numpy as np
    from .features import add_history
    ref = add_history(pdf.sort_values(["entity_id", "ts"]).reset_index(drop=True), "cpu_cores", 24)
    got = build(spark, spark.createDataFrame(pdf)).toPandas().sort_values(["entity_id", "ts"]).reset_index(drop=True)
    for c in ("lag_h_log", "hist_mean_log", "hist_std_log"):
        assert np.allclose(ref[c].fillna(0), got[c].fillna(0), atol=atol), c
