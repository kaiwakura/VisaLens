# Deploying VisaLens

VisaLens is built to run for free on **Streamlit Community Cloud**. The app only reads the
small parquet tables in `data/app/` and the JSON/CSV files in `artifacts/`, so the deployed
app never needs the raw government files, scikit-learn, XGBoost or SHAP.


## What the deployed app needs

| Path | Size (approx.) | Purpose |
|---|---|---|
| `app/` | small | Streamlit pages (`Home.py` is the entry point) |
| `src/visalens/` | small | Imported by the app (`analytics.store`, `config`) |
| `config/visalens.yaml` | tiny | Paths and year ranges |
| `data/app/*.parquet` | ~107 MB (largest file 25 MB) | Pre-aggregated tables queried with DuckDB |
| `artifacts/metrics.json`, `global_importance.csv` | small | Methodology page |
| `requirements.txt` | — | Runtime dependencies only (version ranges) |
| `.streamlit/config.toml` | tiny | Theme colors and font |
| `app/assets/` | tiny | Logo and favicon (SVG) |

`artifacts/model.joblib` is committed for reproducibility but is not loaded by the app:
predictions and their SHAP factors are precomputed into `data/app/predictions.parquet`.

## Steps (Streamlit Community Cloud)

1. Push the repository to GitHub as `visalens` (public or private).
2. Sign in at <https://share.streamlit.io> with GitHub and choose **Create app**.
3. Repository `visalens`, branch `main`, main file path `app/Home.py`.
4. Under **Advanced settings**, pick Python 3.12 (3.11+ works). No secrets are needed.
5. Deploy. The first build installs `requirements.txt` (a few minutes).

Community Cloud installs `requirements.txt` from the repository root and then the app
imports `visalens` from `src/`. `app/Home.py` adds `src/` (and `app/`, for the shared
`ui.py`) to `sys.path`, so no package
install step is needed on the server.

## Limits to know about

- Free apps get between about 690 MB and 2.7 GB of memory depending on load. VisaLens
  uses DuckDB views over parquet, so only the rows for the selected employer are loaded
  into pandas; a local run peaks around 300 MB.
- GitHub blocks files over 100 MB and warns over 50 MB. The largest app file is 25 MB.
  Each data refresh adds a new copy of the changed parquet files to git history, so
  consider squashing data commits or moving `data/app/` to Git LFS or a release asset if
  the repository passes 1 GB.
- Apps go to sleep after about 12 hours without traffic; the first visit wakes them up.
- Check the current limits on the Streamlit documentation before relying on these numbers.

## Updating the data

Run the pipeline locally (`make download` + manual DOL downloads, then `make pipeline`),
check the tests, and commit the regenerated `data/app/` and `artifacts/` files.
The app reads `data_as_of` from `data/app/meta.parquet`, so the footer updates itself.
