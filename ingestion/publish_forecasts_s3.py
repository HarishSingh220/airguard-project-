"""Publish one validated forecast set to private S3 for the API to serve.

Forecast objects are written under a unique run prefix first. The stable
current.json manifest is replaced only after all files upload successfully,
so API readers never combine CSVs from two rebuild runs.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import boto3


FORECAST_FILES = (
    "forecast_10d_station_final.csv",
    "forecast_10d_city_final.csv",
    "forecast_10d_city_aqi_with_category.csv",
)


def main() -> None:
    bucket = os.environ.get("AIRGUARD_S3_BUCKET", "").strip()
    if not bucket:
        raise RuntimeError("AIRGUARD_S3_BUCKET must name the private AirGuard S3 bucket")

    prefix = os.environ.get("AIRGUARD_FORECAST_PREFIX", "airguard/forecasts").strip("/")
    run_id = os.environ.get("GITHUB_RUN_ID", "local")
    attempt = os.environ.get("GITHUB_RUN_ATTEMPT", "1")
    revision = os.environ.get("GITHUB_SHA", "local")
    version_prefix = f"{prefix}/versions/{run_id}-{attempt}"
    region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
    s3 = boto3.client("s3", region_name=region)

    files: dict[str, str] = {}
    for filename in FORECAST_FILES:
        path = Path("outputs") / filename
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Expected non-empty forecast file: {path}")
        key = f"{version_prefix}/{filename}"
        s3.upload_file(
            str(path), bucket, key,
            ExtraArgs={"ContentType": "text/csv", "CacheControl": "private, max-age=60"},
        )
        files[filename] = key

    manifest = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_revision": revision,
        "run_id": run_id,
        "files": files,
    }
    manifest_key = f"{prefix}/current.json"
    s3.put_object(
        Bucket=bucket,
        Key=manifest_key,
        Body=json.dumps(manifest, separators=(",", ":")).encode("utf-8"),
        ContentType="application/json",
        CacheControl="no-cache, no-store, must-revalidate",
    )
    print(f"Published {len(files)} forecast CSVs to s3://{bucket}/{version_prefix}")
    print(f"Current forecast manifest: s3://{bucket}/{manifest_key}")


if __name__ == "__main__":
    main()
