import tomllib
import boto3

# 1) Read the settings from secrets.toml
with open(".streamlit/secrets.toml", "rb") as f:
    cfg = tomllib.load(f)["aws"]

# 2) Connect to AWS with our key
session = boto3.Session(
    aws_access_key_id=cfg["access_key_id"],
    aws_secret_access_key=cfg["secret_access_key"],
    region_name=cfg["region"],
)

# 3) Test S3: list what is inside the bucket
s3 = session.client("s3")
answer = s3.list_objects_v2(Bucket=cfg["bucket"])
print("S3 OK. Inside the bucket:", [o["Key"] for o in answer.get("Contents", [])])

# 4) Test DynamoDB: read the table status
table = session.resource("dynamodb").Table(cfg["table"])
print("DynamoDB OK. Table status:", table.table_status)
