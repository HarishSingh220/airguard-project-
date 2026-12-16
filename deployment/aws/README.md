# AirGuard AWS resources

## Current setup

The available AWS resource is the private S3 bucket:

- Bucket: `airguard-bucket-2007`
- Region: `ap-southeast-2` (Sydney)
- MLflow artifact prefix: `airguard/mlflow-artifacts/`
- Forecast prefix: `airguard/forecasts/`

The retraining workflow uses a dedicated IAM user access key stored as GitHub
Actions secrets because GitHub OIDC is not configured for this account. Create
an IAM user only for this workflow, scope its S3 permissions to
`airguard/mlflow-artifacts/`, and do not use root credentials. Add the key pair
as repository secrets `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`. Never
commit either value. Rotate or revoke the keys if they are exposed or no longer
needed. AWS recommends temporary role credentials where available; this
long-lived-key setup is a fallback for the current account constraint.

The starter IAM policy is [`retrain-s3-policy.json`](retrain-s3-policy.json).
It limits listing and object operations to the MLflow prefix in this bucket.
Attach it only to the dedicated retraining IAM user. The workflow skips a due
retrain until both GitHub secrets are present, and supplies their values only
to the training step.

## Behavior without AWS credentials

- The daily forecast workflow generates forecasts and commits the CSVs to the
  repository. The API reads those checked-out files when `AIRGUARD_S3_BUCKET`
  is unset.
- The 30-day retraining workflow reports a skip when retraining is due and
  either AWS secret is missing. It keeps the currently committed `.joblib`
  models because GitHub runners cannot persist MLflow artifacts without S3
  credentials.
- The frontend and read-only API can be deployed without AWS. The API only
  needs AWS access if it is configured to read forecasts directly from S3.

## Retraining with S3

The workflow writes MLflow model artifacts to
`s3://airguard-bucket-2007/airguard/mlflow-artifacts` in `ap-southeast-2` when
both GitHub Actions secrets are present. It does not use S3 for daily forecasts;
those remain committed to Git.

The API needs a separate read-only identity with `s3:GetObject` scoped to
`arn:aws:s3:::airguard-bucket-2007/airguard/forecasts/*`. Configure:

```text
AIRGUARD_S3_BUCKET=airguard-bucket-2007
AIRGUARD_FORECAST_PREFIX=airguard/forecasts
AWS_REGION=ap-southeast-2
```

Keep the bucket private, use TLS, and scope each identity to its required
prefix. GitHub's workflow identity should be able to write only the MLflow and
forecast prefixes; the API identity should be read-only. Set a lifecycle rule
for old immutable forecast versions if they accumulate.
