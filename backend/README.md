# AirGuard API

A thin, **read-only** FastAPI layer over the files the pipeline already produces
(`outputs/`, `features/`, `params/`). It never calls `.fit()` or `.predict()` itself --
see `app/data_loader.py`'s docstring for why it deliberately avoids importing
`modeling/model_common.py`.

## Run it

```bash
cd backend
pip install -r requirements.txt

# Optional: generate fake-but-shaped sample data so you have something to look
# at before the real pipeline / GitHub Actions have run even once. Run from
# the REPO ROOT, not from backend/:
cd ..
python backend/dev/generate_sample_data.py
cd backend

uvicorn app.main:app --reload --port 8000
```

Interactive docs: http://localhost:8000/docs

## Endpoints

| Method | Path | What it returns |
|---|---|---|
| GET | `/api/health` | Whether `outputs/`/`features/` exist yet, and when the forecast was last generated |
| GET | `/api/stations` | The 5 stations with lat/lon |
| GET | `/api/targets` | AQI, PM25, O3, O3_8H, NOx -- label + unit |
| GET | `/api/forecast/city?target=AQI` | 10-day Delhi-wide forecast (mean across stations); omit `target` for all 5 |
| GET | `/api/forecast/city/aqi-category` | City AQI forecast with CPCB category + color |
| GET | `/api/forecast/station/{station}?target=AQI` | 10-day forecast for one station |
| GET | `/api/forecast/stations/latest?target=AQI` | Tomorrow's (horizon=1) prediction for every station in one call |
| GET | `/api/forecast/all` | The full station x target x horizon forecast table, unfiltered |
| GET | `/api/history/station/{station}?target=AQI&days=30` | Recent actual (observed) daily values for one station |
| GET | `/api/history/city?target=AQI&days=30` | Recent actual Delhi-wide daily values |
| GET | `/api/model/weights?target=AQI` | Ensemble member weights actually used for the current forecast |
| GET | `/api/model/info` | When models were last retrained and up to what date |
| GET | `/api/model/performance?target=AQI&station=Anand%20Vihar&days=90` | Realized forecast MAE, RMSE, bias and interval coverage by horizon (requires `DATABASE_URL`) |
| GET | `/api/ingestion/status?job=fetch_cpcb` | Recent `ingestion_log` rows (requires `DATABASE_URL`; 503 otherwise) |
| GET | `/api/ingestion/status/latest-per-job` | Most recent run of every ingestion job at a glance |
| GET | `/api/ingestion/freshness` | Latest successful ingestion age and freshness status for CPCB snapshot/report, CAMS, FIRMS and Open-Meteo (requires `DATABASE_URL`) |

Forecast, history, model manifest and model-weight endpoints read files already
produced by `rebuild_forecast.yml` or `retrain_model.yml`; they need no database
or ML libraries (xgboost/lightgbm/sklearn). Ingestion status, source freshness and
forecast performance endpoints require `DATABASE_URL`. If a required file or
database table is missing, the endpoint returns `503` with a useful message.

## Configuration

| Env var | Default | Purpose |
|---|---|---|
| `AIRGUARD_REPO_ROOT` | two directories up from this file | Where to find `outputs/`, `features/`, `params/` |
| `AIRGUARD_CORS_ORIGINS` | `http://localhost:5173` | Comma-separated list of allowed frontend origins |
| `AIRGUARD_S3_BUCKET` | unset | When set, the API reads forecast CSVs from this private S3 bucket instead of local `outputs/` |
| `AIRGUARD_FORECAST_PREFIX` | `airguard/forecasts` | Prefix containing `current.json` and immutable forecast run objects |
| `AIRGUARD_S3_CACHE_SECONDS` | `30` | In-process cache for the manifest and forecast objects |
| `AWS_REGION` | unset | AWS region for the S3 client when forecast storage is enabled |
| `DATABASE_URL` | unset | Same Postgres URL the ingestion scripts use; needed for ingestion observability and forecast-performance endpoints |

The daily forecast rebuild archives station forecasts to Neon using
`ingestion/record_forecast_quality.py`. It later compares those stored predictions
with matching station/date observations from the daily feature file. If a rebuild
is repeated for the same origin date, the archive row is refreshed with that run's
prediction rather than creating duplicate samples.
The `/api/model/performance` endpoint reports only forecasts with an observed
actual value; an empty result means there are no matured scored samples for the
selected filters yet. Source freshness thresholds are documented with the
`FRESHNESS_SOURCES` definitions in `backend/app/routers/ingestion.py` and are
intended as operational indicators, not provider service-level guarantees.

When an AWS role is configured, the forecast rebuild publishes the three CSVs
under a unique run prefix, then updates `current.json` last. The API follows
that manifest so it cannot mix files from different rebuilds. Without AWS
credentials, the workflow commits CSVs to the repository and the API reads
those local files. Leave `AIRGUARD_S3_BUCKET` unset for this mode; it is the
default for the current AWS account access.

## Deploying

This is a stateless process reading local files -- deploy it anywhere that can run
`uvicorn`/`gunicorn` and has the repo (with its `outputs/`/`features/`) checked out,
e.g. a small VM or container that pulls the repo on a schedule, or runs as a sidecar
in the same CI artifact as `rebuild_forecast.yml`. There's no `research_retrain.yml`
job anymore (removed), so don't expect `params/`/`ensemble_weights_*.json` to update
automatically -- re-tune manually (see the repo README) when you want fresh ones.
