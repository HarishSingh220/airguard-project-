"""
data_loader.py
Reads the CSV/JSON files the pipeline already produces (outputs/, features/,
params/) and caches them in memory. Forecast CSVs can instead be read from the
private S3 manifest when configured; its short cache TTL makes new rebuilds
visible without mixing files from different runs.

Every loader raises a FileNotFoundDataError (not a bare FileNotFoundError)
for a missing file, which routers turn into a clean 503 with a message
pointing at which GitHub Actions workflow produces that file -- the API
should never 500 just because the pipeline hasn't run yet on a fresh clone.
"""
import io
import json
import os
import threading
import time
from pathlib import Path

import boto3
import pandas as pd
from botocore.exceptions import ClientError

_lock = threading.Lock()
_cache: dict[Path, tuple[float, object]] = {}
_s3_cache: dict[tuple[str, str], tuple[float, object]] = {}
_s3_client = None


class FileNotFoundDataError(FileNotFoundError):
    """A pipeline output file is missing. Carries the workflow that produces it."""

    def __init__(self, path: Path | str, produced_by: str):
        self.path = path
        self.produced_by = produced_by
        super().__init__(
            f"{path} does not exist yet. It is produced by {produced_by}. "
            f"Run that workflow (or the equivalent script locally) first."
        )


class DataSourceUnavailableError(RuntimeError):
    """A configured remote forecast store could not serve its current data."""


def _s3():
    global _s3_client
    if _s3_client is None:
        region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
        _s3_client = boto3.client("s3", region_name=region)
    return _s3_client


def _cached_s3(bucket: str, key: str, loader):
    cache_key = (bucket, key)
    ttl = max(0, int(os.environ.get("AIRGUARD_S3_CACHE_SECONDS", "30")))
    now = time.monotonic()
    with _lock:
        hit = _s3_cache.get(cache_key)
        if hit is not None and now - hit[0] < ttl:
            return hit[1]
    try:
        response = _s3().get_object(Bucket=bucket, Key=key)
        payload = response["Body"].read()
    except ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", "Unknown"))
        uri = f"s3://{bucket}/{key}"
        if code in {"NoSuchKey", "NoSuchBucket", "404", "NotFound"}:
            raise FileNotFoundDataError(uri, "rebuild_forecast.yml (publish_forecasts_s3.py)") from exc
        raise DataSourceUnavailableError(f"Could not read {uri} from S3 ({code}).") from exc
    except Exception as exc:
        raise DataSourceUnavailableError(f"Could not connect to S3 to read s3://{bucket}/{key}.") from exc
    value = loader(payload)
    with _lock:
        _s3_cache[cache_key] = (now, value)
    return value


def _forecast_manifest():
    from . import config

    if not config.FORECAST_S3_BUCKET:
        return None
    try:
        return _cached_s3(
            config.FORECAST_S3_BUCKET,
            config.FORECAST_S3_MANIFEST_KEY,
            lambda payload: json.loads(payload),
        )
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise DataSourceUnavailableError("The current S3 forecast manifest is not valid JSON.") from exc


def read_forecast_csv(path: Path, produced_by: str, parse_dates: list[str] | None = None) -> pd.DataFrame:
    """Read a forecast from the private S3 manifest when configured, else disk."""
    from . import config

    if not config.FORECAST_S3_BUCKET:
        return read_csv(path, produced_by, parse_dates)
    manifest = _forecast_manifest()
    key = manifest.get("files", {}).get(path.name) if isinstance(manifest, dict) else None
    if not isinstance(key, str) or not key:
        raise FileNotFoundDataError(
            f"s3://{config.FORECAST_S3_BUCKET}/{config.FORECAST_S3_MANIFEST_KEY} ({path.name})",
            produced_by,
        )
    return _cached_s3(
        config.FORECAST_S3_BUCKET,
        key,
        lambda payload: pd.read_csv(io.BytesIO(payload), parse_dates=parse_dates),
    ).copy(deep=True)


def forecast_outputs_present() -> bool:
    from . import config

    if not config.FORECAST_S3_BUCKET:
        return config.CITY_FORECAST_CSV.exists()
    try:
        manifest = _forecast_manifest()
        return isinstance(manifest, dict) and bool(manifest.get("files"))
    except (FileNotFoundDataError, DataSourceUnavailableError, json.JSONDecodeError):
        return False


def forecast_generated_at() -> str | None:
    from . import config

    if not config.FORECAST_S3_BUCKET:
        return file_mtime_iso(config.CITY_FORECAST_CSV)
    try:
        value = _forecast_manifest().get("generated_at")
        return value if isinstance(value, str) else None
    except (FileNotFoundDataError, DataSourceUnavailableError, json.JSONDecodeError, AttributeError):
        return None


def _cached(path: Path, loader, produced_by: str):
    if not path.exists():
        raise FileNotFoundDataError(path, produced_by)
    mtime = path.stat().st_mtime
    with _lock:
        hit = _cache.get(path)
        if hit is not None and hit[0] == mtime:
            return hit[1]
    value = loader(path)
    with _lock:
        _cache[path] = (mtime, value)
    return value


def read_csv(path: Path, produced_by: str, parse_dates: list[str] | None = None) -> pd.DataFrame:
    def _load(p):
        return pd.read_csv(p, parse_dates=parse_dates)
    # DataFrames are mutated by callers (filtering, renaming) in some routers, so
    # hand back a copy of the cached frame rather than the cached object itself.
    return _cached(path, _load, produced_by).copy(deep=True)


def read_json(path: Path, produced_by: str):
    def _load(p):
        return json.loads(p.read_text())
    return _cached(path, _load, produced_by)


def df_to_records(df: pd.DataFrame) -> list[dict]:
    """DataFrame -> JSON-safe list of dicts: date/datetime columns become ISO
    date strings, and NaN (which plain json.dumps emits as the non-standard
    literal `NaN`, breaking strict JSON parsers like the browser's) becomes
    None/null.
    """
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = df[col].dt.date.astype(str)
    df = df.astype(object).where(pd.notnull(df), None)
    return df.to_dict(orient="records")


def file_mtime_iso(path: Path) -> str | None:
    if not path.exists():
        return None
    import datetime
    return datetime.datetime.fromtimestamp(path.stat().st_mtime, tz=datetime.timezone.utc).isoformat()
