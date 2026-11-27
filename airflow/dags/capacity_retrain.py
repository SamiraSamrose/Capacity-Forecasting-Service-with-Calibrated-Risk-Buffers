"""Daily retrain: ingest -> train+calibrate -> evaluation gate -> publish (atomic swap, keep previous).

Environment (see .env.example): CAPFC_HOME, CAPFC_RAW_INPUT (synthetic | parquet:<path> | bigquery[:<table>]),
CAPFC_BQ_TABLE, CAPFC_BQ_PROJECT, CAPFC_BQ_LOOKBACK_DAYS, CAPFC_GCS_BUCKET, ARTIFACT_DIR, GATE_MIN_GAIN, GATE_TOL.
The gate refuses to publish unless the candidate beats the last-run baseline MdAPE by GATE_MIN_GAIN (5%) and
has held-out p90/p99 coverage within GATE_TOL (3 points) of nominal. A failed gate leaves the serving model untouched.
"""
import json
import shutil
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow.decorators import dag, task
from airflow.exceptions import AirflowFailException

from capfc.config import Settings
from capfc.ingest import load_raw, upload_artifact
from capfc.pipeline import evaluate_gate

CFG = Settings.from_env()
ART = Path(CFG.artifact_dir) if Path(CFG.artifact_dir).is_absolute() else Path(CFG.capfc_home) / CFG.artifact_dir
RAW = "/tmp/capfc_raw.parquet"
CAND = "/tmp/capfc_candidate"


@dag(schedule="0 3 * * *", start_date=datetime(2026, 1, 1), catchup=False, max_active_runs=1,
     dagrun_timeout=timedelta(minutes=60),
     default_args={"retries": 2, "retry_delay": timedelta(minutes=5), "execution_timeout": timedelta(minutes=30)},
     tags=["capfc"])
def capacity_retrain():
    @task
    def ingest() -> str:
        df = load_raw(CFG.raw_input, bq_table=CFG.bq_table, bq_project=CFG.bq_project,
                      bq_lookback_days=CFG.bq_lookback_days)
        df.to_parquet(RAW, index=False)
        return f"parquet:{RAW}"

    @task
    def train(source: str) -> str:
        subprocess.run([sys.executable, f"{CFG.capfc_home}/scripts/benchmark.py", "--input", source,
                        "--out", CAND, "--artifacts", CAND, "--no-ablation"], check=True, cwd=CFG.capfc_home)
        return CAND

    @task
    def gate(cand: str) -> str:
        targets = json.loads((Path(cand) / "results.json").read_text())["targets"]
        failures = evaluate_gate(targets, CFG.gate_min_gain, CFG.gate_tol)
        if failures:
            raise AirflowFailException("evaluation gate failed: " + "; ".join(failures))  # no retry
        return cand

    @task
    def publish(cand: str):
        ART.mkdir(parents=True, exist_ok=True)
        cur, prev, tmp = ART / "model.joblib", ART / "model.prev.joblib", ART / "model.joblib.tmp"
        if cur.exists():
            shutil.copy2(cur, prev)  # last-known-good for startup fallback / rollback
        shutil.copy2(Path(cand) / "model.joblib", tmp)
        tmp.replace(cur)  # atomic rename
        for f in ("results.json", "series_sample.json"):
            shutil.copy2(Path(cand) / f, ART / f)
        if CFG.gcs_bucket:
            stamp = datetime.utcnow().strftime("%Y%m%dT%H%M%S")
            for f in ("model.joblib", "results.json", "series_sample.json"):
                upload_artifact(ART / f, CFG.gcs_bucket, f"capfc/{stamp}/{f}")
                upload_artifact(ART / f, CFG.gcs_bucket, f"capfc/latest/{f}")

    publish(gate(train(ingest())))


capacity_retrain()
