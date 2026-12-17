from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from .. import config
from .. import db
from ..data_loader import read_json

router = APIRouter(prefix="/model", tags=["model"])


@router.get("/weights", response_model=None)
def ensemble_weights(target: str | None = None):
    """The ensemble weights (per member, per horizon) actually used to produce
    the forecast currently being served -- written by predict_forecast.py,
    copied straight from the file it loaded, so this always matches reality
    even if ensemble_weights_<target>.json is re-tuned later."""
    data = read_json(config.ENSEMBLE_WEIGHTS_USED_JSON, "rebuild_forecast.yml (predict_forecast.py)")
    if target is not None:
        if target not in data:
            raise HTTPException(status_code=404, detail=f"Unknown target {target!r}. "
                                                          f"Valid targets: {list(data)}")
        return {"target": target, "weights_by_horizon": data[target]}
    return [{"target": t, "weights_by_horizon": w} for t, w in data.items()]


@router.get("/info", response_model=None)
def model_info():
    """When the currently-deployed models were last retrained and up to what
    date, per target -- written by train_production_models.py on its
    ~30-day schedule."""
    return read_json(config.TRAINED_AT_JSON, "retrain_model.yml (train_production_models.py)")


@router.get("/performance", response_model=None)
def forecast_performance(
    target: str | None = Query(None, description="Filter to AQI, PM25, O3, O3_8H or NOx"),
    station: str | None = Query(None, description="Filter to one monitoring station"),
    days: int = Query(90, ge=7, le=365, description="Score window, in days"),
):
    """Realized forecast errors grouped by horizon for observed outcomes only."""
    if target is not None and target not in config.TARGET_INFO:
        raise HTTPException(status_code=404, detail=f"Unknown target {target!r}. Valid targets: {list(config.TARGET_INFO)}")
    if station is not None and station not in config.STATION_COORDS:
        raise HTTPException(status_code=404, detail=f"Unknown station {station!r}. Valid stations: {list(config.STATION_COORDS)}")

    engine = db.get_engine()
    if engine is None:
        raise HTTPException(
            status_code=503,
            detail="DATABASE_URL is not configured on this API deployment, so forecast performance is unavailable.",
        )

    filters = ["actual IS NOT NULL", "forecast_date >= CURRENT_DATE - (:days * INTERVAL '1 day')"]
    params = {"days": days}
    if target is not None:
        filters.append("target = :target")
        params["target"] = target
    if station is not None:
        filters.append("station = :station")
        params["station"] = station
    sql = text(f"""
        SELECT target, station, horizon,
               COUNT(*) AS sample_count,
               AVG(absolute_error) AS mae,
               SQRT(AVG(squared_error)) AS rmse,
               AVG(signed_error) AS mean_error,
               AVG(CASE WHEN interval_covered IS NULL THEN NULL
                        WHEN interval_covered THEN 1.0 ELSE 0.0 END) AS interval_coverage,
               MIN(forecast_date) AS first_forecast_date,
               MAX(forecast_date) AS last_forecast_date
        FROM forecast_verification
        WHERE {' AND '.join(filters)}
        GROUP BY target, station, horizon
        ORDER BY target, station, horizon
    """)
    try:
        with engine.connect() as conn:
            items = [dict(row) for row in conn.execute(sql, params).mappings().all()]
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503,
            detail=("Forecast performance is not available yet. Ensure the daily rebuild has initialized "
                    "the forecast_verification table and archived a forecast."),
        ) from exc

    return {
        "window_days": days,
        "target": target,
        "station": station,
        "items": items,
    }
