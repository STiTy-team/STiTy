"""Read-only: list the runs in the team's bucket that match all given words. usage (bench env): python agent/s3_runs.py WORD [WORD ...]"""
import os
import sys
from pathlib import Path

import boto3
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
bucket = os.environ["STITY_S3_BUCKET"].removeprefix("s3://")
bucket, _, prefix = bucket.partition("/")
prefix = prefix or os.environ.get("STITY_S3_PREFIX", "stity/")
pages = boto3.client("s3").get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
total = 0
for page in pages:
    for o in page.get("Contents", []):
        total += 1
        if o["Key"].endswith("summary.json") and all(w in o["Key"] for w in sys.argv[1:]):
            print(o["LastModified"].strftime("%Y-%m-%d %H:%M"), o["Size"], o["Key"])
print("objects seen", total)
