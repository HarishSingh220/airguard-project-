from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from .. import db

router = APIRouter(prefix="/ingestion", tags=["ingestion"])

FRESHNESS_SOURCES = [
    {"key": "cpcb_snapshot", "label": "CPCB live snapshot", "job": "fetch_cpcb",
     "schedule": "Every 15 minutes", "warning_minutes": 60, "stale_minutes": 120},
    {"key": "cpcb_report", "label": "CPCB recent report", "job": "cpcb_recent_report",
     "schedule": "Daily during forecast rebuild", "warning_minutes": 30 * 60, "stale_minutes": 48 * 60},
    {"key": "cams", "label": "CAMS forecast", "job": "fetch_cams",
     "schedule": "Every 3 hours", "warning_minutes": 9 * 60, "stale_minutes": 18 * 60},
    {"key": "firms", "label": "Fire detections (FIRMS)", "job": "fetch_firms",
     "schedule": "Every 3 hours", "warning_minutes": 9 * 60, "stale_minutes": 18 * 60},
    {"key": "weather", "label": "Weather (Open-Meteo)", "job": "fetch_openmeteo",
     "schedule": "Every 3 hours", "warning_minutes": 9 * 60, "stale_minutes": 18 * 60},
]


def _read_ingestion_rows(sql: str, params: dict):
    engine = db.get_engine()
    if engine is None:
        raise HTTPException(
            status_code=503,
            detail="DATABASE_URL is not configured on this API deployment, so ingestion status is unavailable.",
        )
    try:
        with engine.connect() as conn:
            return [dict(row) for row in conn.execute(text(sql), params).mappings().all()]
    except SQLAlchemyError as exc:
        # Do not return connection strings or provider exception details to
        # public API clients. The action logs retain the full diagnostic.
        raise HTTPException(
            status_code=503,
            detail=(
                "The AirGuard database could not serve ingestion status. "
                "Check DATABASE_URL, database reachability, and that ingestion/schema.sql "
                "has been initialized by an ingestion job or deployment preflight."
            ),
        ) from exc


@router.get("/status", response_model=None)
def ingestion_status(
    job: str | None = Query(None, description="Filter to one job, e.g. 'fetch_cpcb', 'retrain_models'"),
    limit: int = Query(20, ge=1, le=200),
):
    """Most recent rows from ingestion_log."""
    sql = (
        "SELECT job, started_at, finished_at, rows_written, status, message "
        "FROM ingestion_log "
        + ("WHERE job = :job " if job else "")
        + "ORDER BY started_at DESC LIMIT :limit"
    )
    params = {"limit": limit, **({"job": job} if job else {})}
    return _read_ingestion_rows(sql, params)


@router.get("/status/latest-per-job", response_model=None)
def latest_per_job():
    """The latest record for each distinct ingestion/training job."""
    sql = (
        "SELECT DISTINCT ON (job) job, started_at, finished_at, rows_written, status, message "
        "FROM ingestion_log ORDER BY job, started_at DESC"
    )
    return _read_ingestion_rows(sql, {})


@router.get("/freshness", response_model=None)
def ingestion_freshness():
    """Latest success and latest attempt for each production input source."""
    engine = db.get_engine()
    if engine is None:
        raise HTTPException(
            status_code=503,
            detail="DATABASE_URL is not configured on this API deployment, so source freshness is unavailable.",
        )

    job_names = [source["job"] for source in FRESHNESS_SOURCES]
    bind_names = {f"job_{index}": job for index, job in enumerate(job_names)}
    placeholders = ", ".join(f":{name}" for name in bind_names)
    sql = text(f"""
        SELECT job, started_at, finished_at, rows_written, status
        FROM ingestion_log
        WHERE job IN ({placeholders})
        ORDER BY job, started_at DESC
    """)
    try:
        with engine.connect() as conn:
            rows = [dict(row) for row in conn.execute(sql, bind_names).mappings().all()]
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503,
            detail="The AirGuard database could not serve source freshness. Check DATABASE_URL and database reachability.",
        ) from exc

    attempts_by_job = {}
    successes_by_job = {}
    for row in rows:
        job = row["job"]
        attempts_by_job.setdefault(job, row)
        status_value = str(row["status"] or "").lower()
        if status_value.startswith("ok"):
            successes_by_job.setdefault(job, row)

    now = datetime.now(timezone.utc)
    items = []
    for source in FRESHNESS_SOURCES:
        job = source["job"]
        latest_attempt = attempts_by_job.get(job)
        latest_success = successes_by_job.get(job)
        succeeded_at = (latest_success or {}).get("finished_at") or (latest_success or {}).get("started_at")
        age_minutes = None
        if succeeded_at is not None:
            if succeeded_at.tzinfo is None:
                succeeded_at = succeeded_at.replace(tzinfo=timezone.utc)
            age_minutes = max(0, int((now - succeeded_at).total_seconds() // 60))

        if age_minutes is None:
            status = "never"
        elif age_minutes >= source["stale_minutes"]:
            status = "stale"
        elif age_minutes >= source["warning_minutes"] or (
            latest_attempt is not None and not str(latest_attempt["status"] or "").lower().startswith("ok")
        ):
            status = "warning"
        else:
            status = "fresh"

        items.append({
            **source,
            "status": status,
            "age_minutes": age_minutes,
            "last_success_at": succeeded_at,
            "last_attempt_at": (latest_attempt or {}).get("finished_at") or (latest_attempt or {}).get("started_at"),
            "last_attempt_status": (latest_attempt or {}).get("status"),
            "last_attempt_rows": (latest_attempt or {}).get("rows_written"),
        })

    status = "stale" if any(item["status"] in {"stale", "never"} for item in items) else (
        "warning" if any(item["status"] == "warning" for item in items) else "fresh"
    )
    return {"status": status, "checked_at": now, "sources": items}
