<p align="center"><img src="app/assets/logo.svg" alt="VisaLens" width="220"></p>

<p align="center"><b>Find companies that hire international students.</b><br>
Search any U.S. employer and see how many students worked there on CPT internships and
OPT, how well it fits your field, and its H-1B and green card sponsorship record.</p>

<p align="center"><a href="https://visalens.streamlit.app/"><b>▶ Try the live app: visalens.streamlit.app</b></a></p>

<p align="center">Version 1.0 · Python · XGBoost · SHAP · DuckDB · Streamlit</p>

VisaLens is a student-first career discovery tool for international students looking for
internships and entry-level jobs. It turns official U.S. government data (ICE, USCIS and
the Department of Labor) into a simple company search, and adds a machine learning model
that forecasts whether an employer will keep filing new H-1B petitions next year, with
the reasons behind each forecast.

<p align="center">
  <img src="docs/images/home.png" alt="VisaLens home page" width="49%">
  <img src="docs/images/dashboard.png" alt="Company page: student employment first, then grades" width="49%">
</p>

## Highlights

- **13 years of official data joined end to end:** 765K USCIS employer-year rows, 7.5M
  DOL labor condition applications and 1.5M PERM cases, resolved to 391K employers.
- **Entity resolution:** name normalization, tax-ID-constrained fuzzy clustering and
  cross-agency linking (97.3% of H-1B LCA cases linked to a USCIS employer).
- **Leakage-safe forecasting:** expanding-window validation and two held-out years.
  XGBoost reaches test PR-AUC 0.82–0.84 against 0.50 for the best rule baseline, and the
  DOL features add 0.05–0.09 PR-AUC over a USCIS-only model.
- **Explainable results:** per-employer SHAP factors in plain English, reliability tags by
  history length, and a methodology page that reports where the model is weak.
- **Lightweight app:** Streamlit + DuckDB over 108 MB of prebuilt parquet, about 300 MB
  of memory, so it runs on a free hosting tier.

## Why

International students usually judge "does this company sponsor?" from rumours, old
forum posts or sites that mix different numbers together. Public data can answer the
question much better, as long as it is presented carefully: an approval rate is not a
hiring rate, an LCA is not a petition, and a certified PERM case is not a green card.
VisaLens keeps these apart and says what each number can and cannot tell you.

## What it does

Search a company (type-ahead over 222,141 resolved H-1B petitioners and 169,461 more
employers seen only in DOL filings). The company page is ordered by what matters most to a
student applying now:

| Section | What it shows | Source and method |
|---|---|---|
| **International Student Employment** (first, no letter) | Students who worked there on CPT and on OPT / STEM OPT: latest count, rank in ICE's top 200, every year listed | ICE SEVP top-200 employer lists, 2017–2019 and 2024 |
| **Career Compatibility** (A–F) | How much of the company's H-1B hiring is in your field | Certified LCAs for occupations linked to your major (CIP→SOC) or job title (O*NET) |
| **H-1B Sponsorship Outlook** (A–F) | How likely the company is to file new H-1B petitions next fiscal year | XGBoost forecast, banded at 85 / 65 / 40 / 15% |
| **Green Card Sponsorship** (no letter) | Green card applications filed for workers who were on an F-1 visa | DOL PERM cases, FY2015–FY2024 |

Detailed records follow in tabs: Student Employment (yearly CPT and OPT / STEM OPT charts,
with unpublished years and unlisted years marked rather than drawn as zero), H-1B
Sponsorship, Jobs & Salaries, Green Cards and Sources. A "How it works" page documents the
data, model and grading rules. Student records show past employment, not whether a
company accepts CPT or OPT today, and VisaLens never turns them into a hiring probability.

Metrics that public data cannot support, such as the share of new hires who are
sponsored, are shown as unavailable rather than estimated. See
[`docs/data_sources.md`](docs/data_sources.md).

<details>
<summary><b>More screenshots</b></summary>

| Student employment records | H-1B sponsorship | Phone |
|---|---|---|
| ![Yearly CPT and OPT counts](docs/images/students.png) | ![H-1B petition history](docs/images/h1b.png) | ![Company page on a phone](docs/images/mobile.png) |

![SHAP factors behind the forecast](docs/images/forecast.png)

![Roles and salaries from DOL LCA data](docs/images/roles.png)

![How it works page](docs/images/methodology.png)

</details>

> **Data build:** USCIS H-1B Employer Data Hub FY2014–FY2026 plus all 48 DOL disclosure
> files (7.47M LCA cases, 1.46M PERM cases, FY2014–FY2026), built 2026-12-06.

## Model results

Task: for employers with initial H-1B activity in the last three fiscal years, predict
whether they will have any initial H-1B worker decision next year. Validated with
expanding-window folds (origins 2021–2023) and tested on later origins (2024, 2025) that
were never used for tuning.

| Test origin → forecast year | Model | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|---|
| 2024 → FY2025 | Rule: active 2 of last 3 years | 0.731 | 0.499 | 0.172 |
| 2024 → FY2025 | XGBoost, USCIS features only | 0.842 | 0.768 | 0.135 |
| 2024 → FY2025 | Logistic regression | 0.867 | 0.798 | 0.124 |
| 2024 → FY2025 | **XGBoost (selected)** | **0.882** | **0.822** | **0.116** |
| 2025 → FY2026 | Rule: active 2 of last 3 years | 0.727 | 0.501 | 0.175 |
| 2025 → FY2026 | XGBoost, USCIS features only | 0.829 | 0.748 | 0.144 |
| 2025 → FY2026 | Logistic regression | 0.877 | 0.806 | 0.123 |
| 2025 → FY2026 | **XGBoost (selected)** | **0.894** | **0.836** | **0.112** |

Positive rate ≈ 31%. Models use 34 features from USCIS petition history, DOL LCA and
PERM filings and industry. Adding the DOL features raised test PR-AUC by 0.05–0.09 on the
same rows, mostly through LCA positions for new hires, which are filed months before the
petitions the label counts. Random forest was close behind (0.819, 0.830). Raw
probabilities are well calibrated (test ECE 0.009–0.019); isotonic recalibration made
them worse and is not used. Accuracy is lower for employers with only one active year
(PR-AUC 0.60 at a 14% positive rate), and the app labels those forecasts as limited
history. Full results:
[`docs/methodology.md`](docs/methodology.md) and [`docs/model_card.md`](docs/model_card.md).

**This is a forecast about an employer's filing activity. It is not anyone's chance of
being hired, sponsored, selected or approved.**

## Architecture

```mermaid
flowchart LR
    subgraph Sources["Official public data"]
        U[USCIS H-1B Employer Data Hub<br/>FY2014–FY2026]
        L[DOL LCA disclosure<br/>FY2014–FY2026]
        P[DOL PERM disclosure<br/>FY2014–FY2026]
        S[ICE SEVP reports]
        R[NCES CIP–SOC · BLS SOC 2010→2018 · O*NET]
    end

    subgraph Pipeline["Python pipeline (make pipeline)"]
        I[Ingest + schema checks<br/>data/ingest_*.py]
        E[Name normalization +<br/>entity resolution]
        F[Point-in-time features<br/>employer × year]
        T[Train + evaluate<br/>baselines · LR · RF · XGBoost]
        X[Score + SHAP factors]
        A[Build app tables]
    end

    subgraph Outputs["Committed outputs"]
        D[(data/app/*.parquet<br/>~108 MB)]
        M[artifacts/<br/>model · metrics.json]
    end

    APP[Streamlit app<br/>DuckDB views + Plotly]

    U & L & P & S & R --> I --> E --> F --> T --> X --> A --> D --> APP
    T --> M --> APP
```

Raw and intermediate files stay out of git. The app only reads the small parquet tables
and `metrics.json`, so it runs on the free Streamlit Community Cloud tier without
scikit-learn, XGBoost or SHAP installed.

## Repository layout

```
app/                    Streamlit app: Home.py (entry, navigation), views/, details.py, ui.py
src/visalens/
  data/                 ingestion, schema checks, name normalization, entity matching
  features/             point-in-time modelling table
  models/               splits, baselines, training, evaluation, calibration, SHAP, scoring
  analytics/            company metrics, occupation mapping, app tables, DuckDB store
config/visalens.yaml    paths, year ranges, model and matching settings
notebooks/              01 EDA · 02 features · 03 model comparison · 04 errors & SHAP · 05 volume
scripts/                downloads, DOL import helper, notebook generator
tests/                  pytest suite (unit, leakage, and app smoke tests)
docs/                   data sources, methodology, model card, learning guide, deployment, roadmap
```

## Run it

Requires Python 3.11 or newer (developed and tested on 3.12 and 3.13). On macOS the
built-in `python3` is 3.9, so install a newer one first (for example `brew install
python@3.12`) and create the environment with it.

Run the app with the committed data (no raw downloads needed):

```bash
git clone https://github.com/kaiwakura/visalens.git && cd visalens
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/Home.py
```

Rebuild everything from raw data:

```bash
make install            # pipeline + dev dependencies, editable install
make download           # USCIS, NCES, O*NET, ICE (about 1.2 GB)
# DOL files: open scripts/dol_downloads.html, click "Download all", wait, then:
make import-dol         # moves them from ~/Downloads into data/raw and verifies sizes
make pipeline           # data → features → train → predict → app-data
make notebooks          # regenerate and execute the analysis notebooks
make test lint
```

Ingesting the DOL files and linking employers takes about 10 minutes, and training about
20 minutes, on a 4-core machine with 16 GB of RAM.

## Quality checks

- `pytest`: 140 tests, including a test that changing future data never changes past
  features, temporal-split and leakage-guard checks, metric and calibration checks,
  entity-matching rules, SOC 2010→2018 harmonization, grading and student-record rules,
  and Streamlit smoke tests of both pages.
- `ruff check` and `ruff format --check` pass.

## Deployment

The app is designed for Streamlit Community Cloud (free): point it at `app/Home.py`, and
it installs `requirements.txt` and reads the committed `data/app/` tables. No secrets are
needed. Steps and limits are in [`docs/deployment.md`](docs/deployment.md).

## Limitations

- USCIS counts are workers on petitions with a first decision in a fiscal year. They are
  not lottery registrations, hires or headcount.
- Only the last four tax-ID digits are public, so name matching can split or (rarely)
  merge employers. Merged variants are listed on every company page.
- Large companies file under several legal entities (e.g. Amazon.com Services LLC and
  Amazon Web Services Inc); VisaLens shows each separately.
- History cannot anticipate policy shocks such as the September 2025 $100,000 H-1B fee
  proclamation.
- DOL filings are linked to USCIS employers by name (DOL tax-ID digits start in FY2024),
  so some employers stay unlinked when each agency uses a different name, for example
  IBM ("INTERNATIONAL BUSINESS MACHINES" in DOL files) and several university systems.

## Roadmap

Occupation-level forecasts, filing-volume forecasting, a measured entity-matching
evaluation, parent-company grouping, and automated refresh. Data the project would need
but no public source provides (internship conversion rates, hiring percentages by major)
is listed separately in [`docs/roadmap.md`](docs/roadmap.md).

## Documentation

- [`docs/methodology.md`](docs/methodology.md): prediction task, features, validation, results and grading rules
- [`docs/model_card.md`](docs/model_card.md): intended use, evaluation and risks
- [`docs/data_sources.md`](docs/data_sources.md): every source, what it can and cannot support
- [`docs/learning_guide.md`](docs/learning_guide.md): the reasoning behind each design choice
- [`docs/deployment.md`](docs/deployment.md) and [`docs/roadmap.md`](docs/roadmap.md)

## Data and license

Code is released under the [MIT License](LICENSE). All data comes from U.S. government
sources (public domain) and O*NET (CC BY 4.0, U.S. Department of Labor, Employment and
Training Administration). VisaLens is not affiliated with any government agency and is
not legal or immigration advice.
