# VisaLens pipeline. Each target is reproducible from the raw files in data/raw/.
PY ?= python

.PHONY: help install download import-dol data features train predict app-data pipeline notebooks test lint app

help:
	@grep -E '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-12s %s\n", $$1, $$2}'

install:  ## Install the package with pipeline and dev dependencies
	$(PY) -m pip install -r requirements-pipeline.txt && $(PY) -m pip install -e . --no-deps

download:  ## Download USCIS, NCES, O*NET and ICE files (DOL files: see scripts/dol_downloads.html)
	bash scripts/download_data.sh

import-dol:  ## Move browser-downloaded DOL files from ~/Downloads into data/raw and verify them
	$(PY) scripts/import_dol_downloads.py

data:  ## Raw files -> cleaned, entity-resolved parquet
	$(PY) -m visalens.data.build

features:  ## Build the employer x origin-year modelling table
	$(PY) -m visalens.features.build_features

train:  ## Model selection, temporal evaluation, final model -> artifacts/
	$(PY) -m visalens.models.train

predict:  ## Score employers at the latest origin year with SHAP factors
	$(PY) -m visalens.models.predict

app-data:  ## Build the parquet tables in data/app/ for the Streamlit app
	$(PY) -m visalens.analytics.build_app_data

pipeline: data features train predict app-data  ## Run everything after download

notebooks:  ## Regenerate and execute the analysis notebooks
	$(PY) scripts/make_notebooks.py
	jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

test:  ## Run unit tests
	$(PY) -m pytest

lint:  ## Ruff lint and format check
	ruff check . && ruff format --check .

app:  ## Run the app locally
	streamlit run app/Home.py
