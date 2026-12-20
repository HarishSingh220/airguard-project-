# Data layout

- `raw/` contains source archives: historical station CSVs and FIRMS downloads.
- `processed/` contains normalized ERA5, CAMS, station, and FIRMS files consumed by feature building. The local station export is generated from Neon and remains Git-ignored.
- `cache/` holds temporary exports from Neon, including live fire detections and forward weather rows. Git ignores this directory.
- `../features/` and `../outputs/` hold model-ready features and forecasts/artifacts.

From the repository root, the pipeline reads and writes the paths under `data/processed/`.
