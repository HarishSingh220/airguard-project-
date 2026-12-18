"""Archive each daily station forecast and score it once observations mature.

Run from the repository root after ``build_features.py`` and
``predict_forecast.py``. Predictions are retained in Neon even though the
working forecast CSV is replaced by the next daily rebuild. A forecast is
scored only when the matching station/date has an observed target value.
"""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sqlalchemy import text

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from db import get_engine, init_schema, log_run  # noqa: E402

FORECAST_PATH = ROOT / "outputs" / "forecast_10d_station_final.csv"
DAILY_FEATURES_PATH = ROOT / "features" / "daily_features.csv"
ACTUAL_COLUMNS = {
    "AQI": "obs_d_AQI",
    "PM25": "obs_d_PM25",
    "O3": "obs_d_O3",
    "O3_8H": "obs_d_O3_max8h",
    "NOx": "obs_d_NOx",
}

ARCHIVE_SQL = text("""
    INSERT INTO forecast_verification (
        origin_date, forecast_date, horizon, station, target,
        prediction, lower_bound, upper_bound
    ) VALUES (
        :origin_date, :forecast_date, :horizon, :station, :target,
        :prediction, :lower_bound, :upper_bound
    )
    ON CONFLICT (origin_date, station, target, horizon) DO UPDATE SET
        forecast_date = EXCLUDED.forecast_date,
        prediction = EXCLUDED.prediction,
        lower_bound = EXCLUDED.lower_bound,
        upper_bound = EXCLUDED.upper_bound,
        updated_at = now()
""")

SCORE_SQL = text("""
    UPDATE forecast_verification
    SET actual = :actual,
        signed_error = :signed_error,
        absolute_error = :absolute_error,
        squared_error = :squared_error,
        interval_covered = :interval_covered,
        scored_at = :scored_at,
        updated_at = now()
    WHERE origin_date = :origin_date
      AND station = :station
      AND target = :target
      AND horizon = :horizon
""")


def _number_or_none(value):
    if pd.isna(value):
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def _load_forecast_rows():
    if not FORECAST_PATH.exists():
        raise FileNotFoundError(f"Missing station forecast file: {FORECAST_PATH}")
    forecasts = pd.read_csv(FORECAST_PATH, parse_dates=["date", "forecast_date"])
    required = {"station", "date", "forecast_date", "horizon", "prediction", "lower", "upper", "target"}
    missing = sorted(required - set(forecasts.columns))
    if missing:
        raise ValueError(f"Station forecast file is missing required columns: {missing}")
    if forecasts.empty:
        raise ValueError("Station forecast file contains no predictions to archive.")

    forecasts["station"] = forecasts["station"].astype(str)
    forecasts["target"] = forecasts["target"].astype(str)
    forecasts["horizon"] = pd.to_numeric(forecasts["horizon"], errors="raise").astype(int)
    forecasts["prediction"] = pd.to_numeric(forecasts["prediction"], errors="coerce")
    forecasts["lower"] = pd.to_numeric(forecasts["lower"], errors="coerce")
    forecasts["upper"] = pd.to_numeric(forecasts["upper"], errors="coerce")
    if forecasts["prediction"].isna().any():
        raise ValueError("Station forecast file contains a missing/non-numeric prediction.")
    unknown_targets = sorted(set(forecasts["target"]) - set(ACTUAL_COLUMNS))
    if unknown_targets:
        raise ValueError(f"Station forecast file has targets without actual-value mappings: {unknown_targets}")
    expected_dates = forecasts["date"].dt.normalize() + pd.to_timedelta(forecasts["horizon"], unit="D")
    bad_dates = forecasts["forecast_date"].dt.normalize() != expected_dates
    if bad_dates.any():
        raise ValueError("Station forecast_date must equal origin date plus horizon.")
    key = ["date", "station", "target", "horizon"]
    if forecasts.duplicated(key).any():
        raise ValueError("Station forecast file contains duplicate origin/station/target/horizon rows.")

    return [
        {
            "origin_date": row.date.date(),
            "forecast_date": row.forecast_date.date(),
            "horizon": int(row.horizon),
            "station": row.station,
            "target": row.target,
            "prediction": float(row.prediction),
            "lower_bound": _number_or_none(row.lower),
            "upper_bound": _number_or_none(row.upper),
        }
        for row in forecasts.itertuples(index=False)
    ]


def _load_actual_values():
    if not DAILY_FEATURES_PATH.exists():
        raise FileNotFoundError(f"Missing daily feature file: {DAILY_FEATURES_PATH}")
    needed = ["station", "date", *ACTUAL_COLUMNS.values()]
    actuals = pd.read_csv(DAILY_FEATURES_PATH, usecols=lambda col: col in set(needed), parse_dates=["date"])
    missing = sorted(set(needed) - set(actuals.columns))
    if missing:
        raise ValueError(f"Daily feature file is missing actual columns: {missing}")
    if actuals.duplicated(["station", "date"]).any():
        raise ValueError("Daily features contain duplicate station/date rows; cannot score forecasts safely.")

    lookup = {}
    for row in actuals.itertuples(index=False, name=None):
        values = dict(zip(actuals.columns, row))
        station = str(values["station"])
        observed_date = values["date"].date()
        for target, column in ACTUAL_COLUMNS.items():
            actual = _number_or_none(values[column])
            if actual is not None:
                lookup[(station, observed_date, target)] = actual
    return lookup


def _archive_predictions(engine, forecasts):
    with engine.begin() as conn:
        conn.execute(ARCHIVE_SQL, forecasts)
    return len(forecasts)


def _score_matured_forecasts(engine, actual_lookup, scored_at):
    # Revisit the recent 90 days so late source corrections can refresh scores;
    # also include older unscored rows in case observations arrived late.
    recheck_since = datetime.now(timezone.utc).date() - timedelta(days=90)
    with engine.connect() as conn:
        pending = conn.execute(text("""
            SELECT origin_date, forecast_date, horizon, station, target,
                   prediction, lower_bound, upper_bound
            FROM forecast_verification
            WHERE actual IS NULL OR forecast_date >= :recheck_since
            ORDER BY forecast_date
        """), {"recheck_since": recheck_since}).mappings().all()

    updates = []
    for row in pending:
        key = (str(row["station"]), row["forecast_date"], str(row["target"]))
        actual = actual_lookup.get(key)
        if actual is None:
            continue
        error = float(row["prediction"]) - actual
        lower, upper = row["lower_bound"], row["upper_bound"]
        covered = None if lower is None or upper is None else bool(lower <= actual <= upper)
        updates.append({
            "origin_date": row["origin_date"],
            "station": row["station"],
            "target": row["target"],
            "horizon": row["horizon"],
            "actual": actual,
            "signed_error": error,
            "absolute_error": abs(error),
            "squared_error": error ** 2,
            "interval_covered": covered,
            "scored_at": scored_at,
        })

    if updates:
        with engine.begin() as conn:
            conn.execute(SCORE_SQL, updates)
    return len(updates)


def main():
    started = datetime.now(timezone.utc)
    engine = get_engine()
    init_schema(engine)
    try:
        forecasts = _load_forecast_rows()
        actual_lookup = _load_actual_values()
        archived = _archive_predictions(engine, forecasts)
        scored = _score_matured_forecasts(engine, actual_lookup, datetime.now(timezone.utc))
        message = f"archived={archived}; matured forecasts scored/refreshed={scored}"
        log_run(engine, "record_forecast_quality", started, datetime.now(timezone.utc), archived, "ok", message)
        print(f"Forecast quality archive: {archived} predictions archived; {scored} scored/refreshed.")
    except Exception as exc:
        log_run(engine, "record_forecast_quality", started, datetime.now(timezone.utc), 0, "error", str(exc))
        raise


if __name__ == "__main__":
    main()
