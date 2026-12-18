"""All communication with AWS (S3 for files, DynamoDB for job records)."""
import json
from decimal import Decimal

import boto3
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
BUCKET = _cfg["bucket"]
TABLE = _cfg["table"]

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
    """List the files that are already in S3 under uploads/."""
    answer = s3.list_objects_v2(Bucket=BUCKET, Prefix="uploads/")
    files = []
    for obj in answer.get("Contents", []):
        if obj["Key"] != "uploads/":
            files.append({"key": obj["Key"], "size_mb": round(obj["Size"] / 1024 / 1024, 2)})
    return files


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
