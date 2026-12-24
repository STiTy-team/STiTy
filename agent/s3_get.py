"""Read-only: copy runs from the team's bucket to agent/s3/<pipeline>__<dataset>__<run>/ . usage (bench env): python agent/s3_get.py KEY_OF_SUMMARY [...]"""
import gzip
import os
import sys
from pathlib import Path

import boto3
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
s3, bucket = boto3.client("s3"), os.environ["STITY_S3_BUCKET"].removeprefix("s3://").partition("/")[0]
for key in sys.argv[1:]:
    folder = key.rsplit("/", 1)[0] + "/"
    dataset, pipeline, run = folder.strip("/").split("/")[-3:]
    dest = ROOT / "agent/s3" / f"{pipeline}__{dataset}__{run}"
    dest.mkdir(parents=True, exist_ok=True)
    for o in s3.list_objects_v2(Bucket=bucket, Prefix=folder).get("Contents", []):
        name = o["Key"].removeprefix(folder)
        if "/" in name or o["Size"] > 30_000_000:
            print("  skipped", name, o["Size"])
            continue
        body = s3.get_object(Bucket=bucket, Key=o["Key"])["Body"].read()
        (dest / name.removesuffix(".gz")).write_bytes(gzip.decompress(body) if name.endswith(".gz") else body)
    print(dest.relative_to(ROOT), sorted(p.name for p in dest.iterdir()))
