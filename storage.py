"""All communication with AWS (S3 for files, DynamoDB for job records)."""
import json
from decimal import Decimal

import boto3
import pandas as pd
import streamlit as st
from boto3.dynamodb.types import TypeDeserializer, TypeSerializer

# ---------- Connection (settings come from .streamlit/secrets.toml) ----------
_cfg = st.secrets["aws"]
_session = boto3.Session(
    aws_access_key_id=_cfg["access_key_id"],
    aws_secret_access_key=_cfg["secret_access_key"],
    region_name=_cfg["region"],
)
s3 = _session.client("s3")
dynamodb = _session.client("dynamodb")
emr = _session.client("emr")
BUCKET = _cfg["bucket"]
TABLE = _cfg["table"]
# EMR settings (optional: if there is no cluster id, the local test runner is used)
EMR_CLUSTER = _cfg.get("emr_cluster_id", "")
SPARK_SCRIPT = _cfg.get("spark_script", f"s3://{BUCKET}/code/spark_job.py")

_ser = TypeSerializer()
_des = TypeDeserializer()


# ---------- Small helpers to convert numbers for DynamoDB ----------
def _to_dynamo(data):
    """DynamoDB does not accept float, so we turn numbers into Decimal."""
    return json.loads(json.dumps(data), parse_float=Decimal)


def _from_dynamo(data):
    """Turn Decimal back into normal int / float."""
    def fix(d):
        return int(d) if d == d.to_integral_value() else float(d)
    return json.loads(json.dumps(data, default=fix))


# ======================= S3: files =======================
def upload_dataset(file_name, file_bytes):
    """Save an uploaded file in S3 under uploads/ and return its key."""
    key = f"uploads/{file_name}"
    s3.put_object(Bucket=BUCKET, Key=key, Body=file_bytes)
    return key


def list_datasets():
    """List the datasets in S3 under uploads/.
    A file directly in uploads/ is one dataset.
    A folder inside uploads/ (for example uploads/flights/ with many Parquet files) is ONE dataset."""
    files, folders = [], {}
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix="uploads/"):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith("/"):
                continue
            parts = key.split("/")
            if len(parts) == 2:                          # uploads/file.csv
                files.append({"key": key, "size_mb": round(obj["Size"] / 1024 / 1024, 2),
                              "is_folder": False, "first_file": key, "files": 1})
            else:                                        # uploads/folder/part-1.parquet
                folder = f"uploads/{parts[1]}/"
                f = folders.setdefault(folder, {"key": folder, "size_mb": 0, "is_folder": True,
                                                "first_file": key, "files": 0})
                f["size_mb"] += obj["Size"] / 1024 / 1024
                f["files"] += 1
    for f in folders.values():
        f["size_mb"] = round(f["size_mb"], 2)
    return files + list(folders.values())


def preview_parquet(key, rows):
    """Read only the first rows of a big Parquet file, without downloading all of it."""
    import pyarrow.fs
    import pyarrow.parquet as pq
    fs = pyarrow.fs.S3FileSystem(access_key=_cfg["access_key_id"],
                                 secret_key=_cfg["secret_access_key"], region=_cfg["region"])
    with fs.open_input_file(f"{BUCKET}/{key}") as f:
        batch = next(pq.ParquetFile(f).iter_batches(batch_size=rows))
    df = batch.to_pandas()
    # Use simple column types, so the cleaning page works the same as with CSV files
    for col in df.columns:
        dtype = df[col].dtype
        if isinstance(dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(dtype):
            df[col] = df[col].astype(object)
        elif pd.api.types.is_extension_array_dtype(dtype) and pd.api.types.is_numeric_dtype(dtype):
            df[col] = df[col].astype("float64")
    return df


def open_dataset(key):
    """Open a file from S3 (returns a stream that pandas can read)."""
    return s3.get_object(Bucket=BUCKET, Key=key)["Body"]


def save_result(job_id, result):
    """Save the result of a job in S3 under results/ and return its key."""
    key = f"results/{job_id}.json"
    s3.put_object(Bucket=BUCKET, Key=key, Body=json.dumps(result, indent=2).encode("utf-8"),
                  ContentType="application/json")
    return key


def s3_path(key):
    return f"s3://{BUCKET}/{key}"


def read_result(key):
    """Read a result file (JSON) from S3."""
    body = s3.get_object(Bucket=BUCKET, Key=key)["Body"].read()
    return json.loads(body)


# ======================= EMR: running Spark jobs =======================
def emr_ready():
    """True if a cluster id is written in secrets.toml."""
    return bool(EMR_CLUSTER)


def core_workers():
    """Number of running worker (CORE) machines in the cluster."""
    try:
        answer = emr.list_instances(ClusterId=EMR_CLUSTER, InstanceGroupTypes=["CORE"],
                                    InstanceStates=["RUNNING"])
        return len(answer["Instances"])
    except Exception:
        return None


def submit_spark_step(job_id, analysis, params, output_key):
    """Send the job to the EMR cluster as a spark-submit step and return the step id."""
    args = ["spark-submit", SPARK_SCRIPT,
            "--job-id", job_id,
            "--input", params["input_s3"],
            "--analysis", analysis,
            "--params", json.dumps(params),
            "--output", s3_path(output_key)]
    workers = core_workers()
    if workers:
        args += ["--workers", str(workers)]
    answer = emr.add_job_flow_steps(
        JobFlowId=EMR_CLUSTER,
        Steps=[{"Name": f"job-{job_id}",
                "ActionOnFailure": "CONTINUE",          # a failed job must not stop the cluster
                "HadoopJarStep": {"Jar": "command-runner.jar", "Args": args}}])
    return answer["StepIds"][0]


def step_status(step_id):
    """State of an EMR step: PENDING, RUNNING, COMPLETED, FAILED, CANCELLED ..."""
    status = emr.describe_step(ClusterId=EMR_CLUSTER, StepId=step_id)["Step"]["Status"]
    times = status.get("Timeline", {})
    fail = status.get("FailureDetails", {})
    reason = " ".join(x for x in [fail.get("Reason"), fail.get("Message")] if x)
    if fail.get("LogFile"):
        reason += f" (log: {fail['LogFile']})"
    return {"state": status["State"],
            "start": times.get("StartDateTime"),
            "end": times.get("EndDateTime"),
            "reason": reason or status.get("StateChangeReason", {}).get("Message", "")}


# ======================= DynamoDB: job records =======================
def save_job(job):
    item = {k: _ser.serialize(v) for k, v in _to_dynamo(job).items()}
    dynamodb.put_item(TableName=TABLE, Item=item)


def get_job(job_id):
    answer = dynamodb.get_item(TableName=TABLE, Key={"job_id": {"S": job_id}})
    if "Item" not in answer:
        return None
    return _from_dynamo({k: _des.deserialize(v) for k, v in answer["Item"].items()})


def update_job(job_id, changes):
    job = get_job(job_id)
    if job is not None:
        job.update(changes)
        save_job(job)


def load_jobs():
    """Read all jobs from the table, oldest first."""
    jobs = []
    for page in dynamodb.get_paginator("scan").paginate(TableName=TABLE):
        for item in page["Items"]:
            jobs.append(_from_dynamo({k: _des.deserialize(v) for k, v in item.items()}))
    return sorted(jobs, key=lambda j: j["submitted_at"])
