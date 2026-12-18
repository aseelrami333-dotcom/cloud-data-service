import threading
import time
import uuid
from datetime import datetime

import storage


def now():
    """Current time as text, e.g. 2026-12-15 15:00:00"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def load_jobs():
    """Read all jobs (from DynamoDB)."""
    return storage.load_jobs()


def create_job(dataset, analysis, params):
    """Create a new job with status QUEUED, save it in DynamoDB and return its id."""
    job = {
        "job_id": uuid.uuid4().hex[:8],
        "dataset": dataset,
        "analysis": analysis,
        "params": params,
        "status": "QUEUED",
        "submitted_at": now(),
        "started_at": None,
        "finished_at": None,
        "duration_sec": None,
        "error": None,
        "result": None,
        "result_s3": None,
    }
    storage.save_job(job)
    return job["job_id"]


def update_job(job_id, **changes):
    """Change some fields of one job (for example its status)."""
    storage.update_job(job_id, changes)


# ------------------------------------------------------------------
# TEMPORARY local runner (pretends to be Spark).
# Later this will be replaced by sending the job to the EMR cluster.
# ------------------------------------------------------------------
def demo_result(df, analysis, params):
    """A simple result computed locally, until the real Spark code is ready."""
    if analysis == "Classification" and not params.get("target"):
        raise ValueError("Classification needs a target column.")

    numeric = df.select_dtypes(include="number")
    stats = {}
    for col in numeric.columns:
        stats[col] = {
            "min": float(numeric[col].min()),
            "max": float(numeric[col].max()),
            "mean": round(float(numeric[col].mean()), 3),
        }

    return {
        "mode": "LOCAL DEMO (the real Spark result will replace this)",
        "measures": {
            "rows": int(len(df)),
            "columns": int(df.shape[1]),
            "missing_cells": int(df.isnull().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()),
        },
        "numeric_stats": stats,
    }


def run_local(job_id, df, analysis, params):
    """Run the job in the background: QUEUED -> RUNNING -> COMPLETED / FAILED."""
    def worker():
        time.sleep(3)                      # waiting in the queue
        start = time.time()
        update_job(job_id, status="RUNNING", started_at=now())
        try:
            time.sleep(15)                 # pretend Spark is working
            result = demo_result(df, analysis, params)
            key = storage.save_result(job_id, result)          # result file -> S3
            update_job(job_id, status="COMPLETED", finished_at=now(),
                       duration_sec=round(time.time() - start, 2),
                       result=result, result_s3=storage.s3_path(key))
        except Exception as e:
            update_job(job_id, status="FAILED", finished_at=now(),
                       duration_sec=round(time.time() - start, 2), error=str(e))

    threading.Thread(target=worker, daemon=True).start()