"""Runtime configuration. Every option can be overridden through an environment variable (see .env.example)."""
import os
from dataclasses import dataclass
from typing import Optional


def _env(name, default, cast=str):
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        return cast(raw)
    except ValueError as e:
        raise ValueError(f"invalid value for {name}: {raw!r}") from e


@dataclass(frozen=True)
class Settings:
    # serving
    artifact_dir: str = "artifacts"
    dashboard_dist: str = "dashboard/dist"
    log_level: str = "INFO"
    port: int = 8080
    request_timeout_s: float = 5.0
    max_items: int = 5000
    cors_origins: str = "*"
    plan_draws: int = 2000
    # coverage monitor
    monitor_window: int = 500
    monitor_min_obs: int = 50
    monitor_alarm_p90: float = 0.80
    monitor_alarm_p99: float = 0.95
    monitor_dedup: int = 10000
    # retrain gate
    gate_min_gain: float = 0.05
    gate_tol: float = 0.03
    # data / GCP integrations (optional)
    raw_input: str = "synthetic"          # synthetic | parquet:<path|gs://...> | bigquery[:<project.dataset.table>]
    bq_table: Optional[str] = None
    bq_project: Optional[str] = None
    bq_lookback_days: int = 36
    gcs_bucket: Optional[str] = None      # mirror published artifacts to gs://<bucket>/capfc/
    capfc_home: str = "/opt/capfc"        # repo root on the Airflow worker

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            artifact_dir=_env("ARTIFACT_DIR", cls.artifact_dir),
            dashboard_dist=_env("DASHBOARD_DIST", cls.dashboard_dist),
            log_level=_env("LOG_LEVEL", cls.log_level),
            port=_env("PORT", cls.port, int),
            request_timeout_s=_env("REQUEST_TIMEOUT_S", cls.request_timeout_s, float),
            max_items=_env("MAX_ITEMS", cls.max_items, int),
            cors_origins=_env("CORS_ORIGINS", cls.cors_origins),
            plan_draws=_env("PLAN_DRAWS", cls.plan_draws, int),
            monitor_window=_env("MONITOR_WINDOW", cls.monitor_window, int),
            monitor_min_obs=_env("MONITOR_MIN_OBS", cls.monitor_min_obs, int),
            monitor_alarm_p90=_env("MONITOR_ALARM_P90", cls.monitor_alarm_p90, float),
            monitor_alarm_p99=_env("MONITOR_ALARM_P99", cls.monitor_alarm_p99, float),
            monitor_dedup=_env("MONITOR_DEDUP", cls.monitor_dedup, int),
            gate_min_gain=_env("GATE_MIN_GAIN", cls.gate_min_gain, float),
            gate_tol=_env("GATE_TOL", cls.gate_tol, float),
            raw_input=_env("CAPFC_RAW_INPUT", cls.raw_input),
            bq_table=_env("CAPFC_BQ_TABLE", None),
            bq_project=_env("CAPFC_BQ_PROJECT", None),
            bq_lookback_days=_env("CAPFC_BQ_LOOKBACK_DAYS", cls.bq_lookback_days, int),
            gcs_bucket=_env("CAPFC_GCS_BUCKET", None),
            capfc_home=_env("CAPFC_HOME", cls.capfc_home),
        )
