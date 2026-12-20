# AirGuard — Delhi NCR air-quality forecasting

AirGuard builds 10-day daily forecasts for AQI, PM2.5, ozone, ozone 8-hour maximum and NOx across five Delhi monitoring stations. It combines station observations with ERA5/CAMS atmospheric context and FIRMS fire indicators.

This repository contains the Python ingestion and modeling pipeline, a read-only FastAPI backend, a React/Vite dashboard, persistent MLflow tracking/registry integration, and four GitHub Actions workflows.

## Start here

- **[Production deployment runbook](docs/DEPLOYMENT_RUNBOOK.md)** — deployment steps and operational checks.
- **[Development and deployment guide](docs/DEVELOPMENT_AND_DEPLOYMENT_GUIDE.md)** — local setup, data migration, GitHub Actions and hosting.
- **[MLflow guide](docs/MLFLOW_GUIDE.md)** — tracking, model registry and artifact storage.

## Architecture

| Area | Location |
|---|---|
| Forecast feature generation | `modeling/build_features.py`, `features/` |
| Live and historical ingestion | `ingestion/` |
| Historical and exported data | `data/raw/`, `data/processed/` |
| Temporary ingestion exports | `data/cache/` (ignored by Git) |
| Fixed production hyperparameters/weights | `params/` |
| Joblib production retraining | `modeling/train_production_models.py` |
| Daily joblib inference | `modeling/predict_forecast.py` |
| Optional MLflow registry inference | `modeling/predict_forecast_mlflow.py` |
| MLflow integration | `modeling/mlflow_utils.py`, `docs/MLFLOW_GUIDE.md` |
| FastAPI API | `backend/app/` |
| React/Vite frontend | `frontend/` |
| GitHub Actions | `.github/workflows/` |
| Documentation | `docs/` (`docs/archive/` contains historical audits and patch notes) |

## Local development (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r ingestion/requirements.txt
python -m pip install -r backend/requirements.txt
Copy-Item .env.example .env
```

Run the API in one terminal:

```powershell
Set-Location backend
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Run the frontend in another terminal:

```powershell
Set-Location frontend
Copy-Item .env.example .env.local
npm install
npm run dev
```

Open `http://localhost:5173`; FastAPI docs are at `http://localhost:8000/docs`.

## Production workflows

1. `ingest.yml` — FIRMS, Open-Meteo and CAMS every three hours.
2. `ingest_cpcb.yml` — CPCB polling every 15 minutes.
3. `rebuild_forecast.yml` — daily feature/forecast refresh using existing `.joblib` models.
4. `retrain_model.yml` — daily 30-day due-check; when due, refit with the fixed committed parameter JSONs and log to MLflow only when an AWS role is configured. Otherwise it reports a skip and keeps using the committed models.

There is no automated hyperparameter-tuning workflow. `modeling/tune_parameters_offline.py` is local-only and writes preview candidates under `outputs/parameter_tuning_preview/`; it never overwrites `params/`.

## Important data/model note

The final source bundle intentionally excludes private credentials and local MLflow state. The source upload used to assemble this package also omitted production `.joblib` model binaries; restore your existing `outputs/models/` directory from your local copy before running real forecasts. The bundled forecast files have a demo marker, and the bundled historical data ends on 2025-12-31. Follow the guide to migrate history, configure live ingestion and generate fresh production forecasts before using the dashboard operationally.
