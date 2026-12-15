# AirGuard MLflow: persistent tracking, artifacts and registry

AirGuard now uses MLflow for durable experiment tracking and a model registry,
without changing the daily joblib-based production forecast path.

## Architecture

| Concern | Production location | Why |
|---|---|---|
| Run metadata, params, metrics and registry aliases | Persistent PostgreSQL | Survives short-lived GitHub Actions runners |
| Pyfunc model packages, OOF bands and run artifacts | S3-compatible object storage | The model files remain fetchable from later runs and other machines |
| Operational inference models | `outputs/models/**/*.joblib` | Existing `predict_forecast.py` keeps serving without MLflow |
| Fixed hyperparameters and ensemble weights | `params/*.json` | Production retraining reads these files only |

`mlruns/` and `mlflow.db` are local development stores and are ignored by Git.
They are not the production MLflow persistence layer.

Each call to `train_production_models.py` logs one parent retrain run and one
nested run per target. Child runs include the target, training cutoff, model
members, fixed parameter files, per-horizon MAE/RMSE, average MAE/RMSE, OOF
residual bands, and a manifest. A single registered model per target packages
the full target ensemble across all ten horizons. The new version receives the
`staging` alias; it receives `production` only if its finite OOF average MAE is
no worse than the current production alias (or no production alias exists).

## One-time infrastructure setup

For durable production retraining, you need two persistent services:

1. A PostgreSQL database reachable from GitHub Actions and your deployment
   environment. MLflow creates its own tables in this database; it does not
   overwrite AirGuard's ingestion tables.
2. A private S3 bucket for MLflow artifacts. The existing bucket is
   `airguard-bucket-2007` in `ap-southeast-2`; the artifact prefix is
   `airguard/mlflow-artifacts`. GitHub Actions can write to it only when a
   working AWS identity is configured. This account currently cannot create
   the OIDC IAM role, so the workflow treats S3 as optional: forecast rebuilds
   commit their CSVs to Git, and due retraining is skipped until AWS access is
   available. The dashboard and daily joblib forecast do not need S3.

Add the following in GitHub repository **Settings → Secrets and variables →
Actions**:

| Setting | Required | Example / purpose |
|---|---:|---|
| `DATABASE_URL` | Yes | `postgresql://user:password@host:5432/db?sslmode=require` |
| GitHub variable `AWS_ROLE_TO_ASSUME` | Optional | ARN of a GitHub Actions IAM role configured for OIDC; without it scheduled retraining is skipped and forecasts use Git storage |
| `MLFLOW_ARTIFACT_URI` | In workflow when role exists | Uses the AirGuard bucket's `airguard/mlflow-artifacts` prefix |
| `AWS_DEFAULT_REGION` | In workflow when role exists | `ap-southeast-2` |
| `MLFLOW_TRACKING_URI` | Optional | Overrides `DATABASE_URL` when using a separate tracking server |
| `MLFLOW_REGISTRY_URI` | Optional | Overrides the tracking URI for the registry |

The bucket must exist before enabling S3 publishing. The GitHub role needs
MLflow artifact read/write access under `airguard/mlflow-artifacts/` and forecast
publish access under `airguard/forecasts/`. The API must use a separate,
read-only runtime role limited to `airguard/forecasts/`. Never make the bucket
public or use permanent IAM user keys in GitHub.

Do not commit `.env`. For local work, configure the AWS CLI with an SSO/profile
credential provider and set `MLFLOW_ARTIFACT_URI` and `AWS_DEFAULT_REGION`;
`boto3` uses the normal AWS credential chain. The root `.env` is loaded
automatically by `mlflow_utils.py` and `train_production_models.py`.

## Run and inspect locally

```powershell
python -m pip install -r requirements-production.txt
python build_features.py
python train_production_models.py
python mlflow_compare_runs.py --n 5
```

When `DATABASE_URL` and `MLFLOW_ARTIFACT_URI` are set, local runs write to the
same durable stores used by Actions. Without remote settings, local-only
experiments use `sqlite:///mlflow.db` and the local artifact store; those runs
are not visible to another machine and should not be treated as production
registry artifacts.

To start the MLflow browser UI against the PostgreSQL tracking store:

```powershell
mlflow ui --backend-store-uri "$env:DATABASE_URL" --host 127.0.0.1 --port 5000
```

Open `http://127.0.0.1:5000`. The process running the UI also needs AWS
credentials with read access to the MLflow artifact prefix.

## Model serving options

The default daily GitHub Action continues to use `predict_forecast.py`, which
loads the committed `.joblib` files. This is intentional: it keeps the
forecasting path independent of MLflow uptime and registry availability.

For registry-backed inference, run after at least one successful production
retrain has registered and promoted each target:

```powershell
python predict_forecast_mlflow.py
```

This loads `models:/airguard-<target>@production` for each target and writes
separate `*_mlflow.csv` outputs. The registry-backed service needs access to
PostgreSQL and the S3-compatible artifact store. It does not fit or tune a
model.

## Parameter policy: fixed in Actions, tuning offline only

The scheduled 30-day workflow only refits models using the committed
`params/best_params_*.json` and `params/ensemble_weights_*.json`. It never
changes these files. The old scheduled `research_retrain.yml` workflow should
be deleted from the GitHub repository; it is deliberately not part of this
project package.

The standalone `tune_parameters_offline.py` is the only supported full tuning
entry point. It does not call MLflow or any external service. It writes preview
JSONs and a score report to `outputs/parameter_tuning_preview/` by default:

```powershell
python build_features.py
python tune_parameters_offline.py --trials 10
```

The tuner is intentionally report-only: it has no option to replace
`params/*.json`. Keep those committed files fixed. Do not add this script to a
GitHub Actions workflow or schedule. The old
walk-forward notebook remains as research material with `RUN_TUNING=False` and
`RUN_SHAP=False` by default; it is not run by production Actions.

## Troubleshooting

- **AWS OIDC role unavailable:** expected on this account for now. Daily forecast
  rebuilds continue and commit the forecast CSVs to Git; retraining reports a
  skip when due. To resume scheduled retraining, configure a valid AWS role and
  `AWS_ROLE_TO_ASSUME` variable.
- **`MLFLOW_ARTIFACT_URI` missing:** retraining is not run in GitHub Actions
  without the AWS role; local development can still use MLflow's local artifact
  store, which is not durable or shared across machines.
- **`NoCredentialsError` / S3 access denied:** verify key/secret, region,
  endpoint and bucket policy.
- **Old experiment points at `file:///...`:** MLflow experiment artifact
  locations are immutable. `mlflow_utils.py` creates a separate
  `AirGuard-Production-Retrain-remote-artifacts` experiment rather than
  continuing to register models whose files live on an ephemeral runner.
- **Registry model version cannot load from another machine:** confirm that
  the registered version's `artifact_uri` starts with the configured S3
  bucket/prefix and that the consuming process has object-store access.
- **Daily forecast still works while MLflow is unavailable:** expected. The
  main production forecast is joblib-based and deliberately independent of
  the registry.
