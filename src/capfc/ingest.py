"""Data ingestion: schema validation, dense hourly-grid enforcement, and source loaders.

Sources (`source` string):
    synthetic                      deterministic generator (capfc.data)
    parquet:<path>                 local path or gs://bucket/path.parquet (needs pyarrow [+ gcsfs for gs://])
    bigquery[:<project.dataset.table>]   needs google-cloud-bigquery + credentials (ADC / service account)
"""
import logging

import numpy as np
import pandas as pd

from .constants import REGIONS, TIERS
from .data import generate

log = logging.getLogger("capfc.ingest")

STATIC_COLS = ["tier", "region", "n_shards", "replicas", "fanout"]
TARGET_COLS = ["cpu_cores", "mem_gb"]
REQUIRED = ["entity_id", "ts"] + STATIC_COLS + TARGET_COLS


def validate_schema(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    bad_t = set(df["tier"].unique()) - set(TIERS)
    bad_r = set(df["region"].unique()) - set(REGIONS)
    if bad_t or bad_r:
        raise ValueError(f"unknown tier/region values: {sorted(bad_t | bad_r)}")
    out = df[REQUIRED].copy()
    out["ts"] = pd.to_datetime(out["ts"], utc=True).dt.tz_convert(None).dt.floor("h")
    return out


def assert_dense(df: pd.DataFrame) -> None:
    """Rows must be sorted by (entity_id, ts) with exactly one row per entity per hour."""
    e = df["entity_id"].to_numpy()
    ts = df["ts"].to_numpy().astype("datetime64[s]").astype("int64")
    if len(e) < 2:
        return
    if (e[1:] < e[:-1]).any():
        raise ValueError("frame must be sorted by entity_id")
    same = e[1:] == e[:-1]
    if (np.diff(ts)[same] != 3600).any():
        raise ValueError("timestamps must be contiguous hourly with no duplicates per entity")


def ensure_dense(df: pd.DataFrame, max_gap: int = 3) -> pd.DataFrame:
    """Reindex every entity to the fleet-wide hourly grid.

    Gaps of up to `max_gap` hours (and non-positive/NaN measurements) are filled by log-linear
    interpolation; entities with longer gaps or that do not span the whole grid are dropped.
    """
    d = validate_schema(df).sort_values(["entity_id", "ts"]).drop_duplicates(["entity_id", "ts"], keep="last")
    for c in TARGET_COLS:
        d.loc[~(d[c] > 0), c] = np.nan
    grid = pd.date_range(d["ts"].min(), d["ts"].max(), freq="h")
    kept, dropped = [], 0
    for eid, g in d.groupby("entity_id", sort=True):
        g = g.set_index("ts").reindex(grid)
        g[STATIC_COLS] = g[STATIC_COLS].ffill().bfill()
        for c in TARGET_COLS:
            g[c] = np.exp(np.log(g[c]).interpolate(limit=max_gap, limit_area="inside"))
        if g[TARGET_COLS].isna().any().any():
            dropped += 1
            continue
        g["entity_id"] = eid
        kept.append(g.rename_axis("ts").reset_index())
    if not kept:
        raise ValueError("no entity has a usable continuous history")
    out = pd.concat(kept, ignore_index=True)
    for c in ("n_shards", "replicas", "fanout"):
        out[c] = out[c].round().astype(int)
    out["entity_id"] = out["entity_id"].astype("int32")
    log.info("densified", extra={"ctx": {"entities_kept": len(kept), "entities_dropped": dropped, "rows": len(out)}})
    return out[REQUIRED]


def _read_bigquery(table, project, lookback_days):
    if not table:
        raise ValueError("bigquery source needs a table (CAPFC_BQ_TABLE or 'bigquery:<project.dataset.table>')")
    from google.cloud import bigquery  # noqa: WPS433 (optional dependency)
    client = bigquery.Client(project=project)
    sql = (f"SELECT {', '.join(REQUIRED)} FROM `{table}` "
           f"WHERE ts >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL {int(lookback_days)} DAY)")
    return client.query(sql).to_dataframe()


def load_raw(source="synthetic", *, entities=600, days=36, seed=7, bq_table=None, bq_project=None,
             bq_lookback_days=36) -> pd.DataFrame:
    """Load raw entity-hour rows from `source` and return a validated, dense, sorted frame."""
    if source == "synthetic":
        return generate(entities, days, seed)
    if source.startswith("parquet:"):
        raw = pd.read_parquet(source.split(":", 1)[1])
    elif source == "bigquery" or source.startswith("bigquery:"):
        table = source.split(":", 1)[1] if ":" in source else bq_table
        raw = _read_bigquery(table, bq_project, bq_lookback_days)
    else:
        raise ValueError(f"unknown input source: {source!r}")
    return ensure_dense(raw)


def upload_artifact(local_path, bucket, blob_name):
    """Mirror a published artifact to GCS (needs google-cloud-storage + credentials)."""
    from google.cloud import storage  # noqa: WPS433 (optional dependency)
    storage.Client().bucket(bucket).blob(blob_name).upload_from_filename(str(local_path))
    log.info("artifact uploaded", extra={"ctx": {"bucket": bucket, "blob": blob_name}})
