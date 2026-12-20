# Modeling pipeline

This folder contains feature engineering, training, and forecast inference code.
Run commands from the repository root so the configured `data/`, `features/`,
`params/`, and `outputs/` paths resolve consistently.

```powershell
python modeling/build_features.py
python modeling/train_production_models.py  # when retraining is due
python modeling/predict_forecast.py
```

The API remains under `backend/`, and external data ingestion remains under
`ingestion/`.
