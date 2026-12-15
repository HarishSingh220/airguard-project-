# AirGuard AWS resources

## Current setup

The available AWS resource is the private S3 bucket:

- Bucket: `airguard-bucket-2007`
- Region: `ap-southeast-2` (Sydney)
- MLflow artifact prefix: `airguard/mlflow-artifacts/`
- Forecast prefix: `airguard/forecasts/`

The AWS Free account experience currently blocks the IAM/OIDC configuration
needed for GitHub Actions to assume a role. The bucket can remain private, but
this repository does not try to access it until a valid AWS identity is
available. Do not add unverified or shared AWS credentials to the repository.

## Behavior without AWS credentials

- The daily forecast workflow generates forecasts and commits the CSVs to the
  repository. The API reads those checked-out files when `AIRGUARD_S3_BUCKET`
  is unset.
- The 30-day retraining workflow reports a skip when retraining is due. It
  keeps the currently committed `.joblib` models because GitHub runners cannot
  persist MLflow artifacts in the private bucket without AWS credentials.
- The frontend and read-only API can be deployed without AWS. The API only
  needs AWS access if it is configured to read forecasts directly from S3.

## When AWS access is available

Set the GitHub Actions variable `AWS_ROLE_TO_ASSUME` to the ARN of a role that
trusts this repository's GitHub OIDC identity. The current workflow then
uploads completed forecast sets to `airguard/forecasts/` and enables scheduled
retraining with MLflow artifacts in `airguard/mlflow-artifacts/`.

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
