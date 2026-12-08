# VisaLens learning guide

This guide explains the ideas behind VisaLens for someone who wants to understand, defend
or extend the project. The source code keeps its comments short; the explanations live
here. Read it next to the code paths given in each section.

## 1. The question the model answers

> For an employer that sponsored at least one *initial* H-1B worker in the last three
> fiscal years, will USCIS decide at least one initial H-1B petition for it next year?

Why this framing:

- **It is observable in public data.** The USCIS H-1B Employer Data Hub publishes, per
  employer and fiscal year, how many workers had petitions approved or denied. "Filed
  again" is therefore a fact we can check, not an opinion.
- **It is about the employer, not the applicant.** Nothing public links an individual's
  application to an outcome, so a per-person "chance of being sponsored" cannot be
  estimated honestly. The app says this next to every forecast.
- **"Initial" means new sponsorship.** Initial = new employment + new concurrent +
  change of employer. These are the petitions a job seeker cares about. Continuing
  petitions (extensions, amendments) are for people already sponsored, so they are used
  as *features* but not as the label.

Code: `src/visalens/features/build_features.py` (`uscis_panel`, `build_modelling_table`).

## 2. Data engineering

### Sources and what each can and cannot say

See `docs/data_sources.md` for the full table. The short version:

| Source | Unit | What it supports |
|---|---|---|
| USCIS H-1B Employer Data Hub | workers on petitions with a first decision, per employer and year | volume, approval rates, initial vs continuing |
| DOL LCA disclosure | Labor Condition Applications (one per case, can cover several workers) | job titles, SOC codes, wages, worksites |
| DOL PERM disclosure | permanent labor certification cases | green card *labor certification*, not green card approval |
| ICE SEVP reports | aggregates (top employers, national totals) | CPT / OPT context only, never per-person |
| NCES CIP–SOC crosswalk, O*NET | reference tables | major → occupation, job title → occupation |

An LCA is not a petition, and a certified PERM case is not a green card. The app keeps
these numbers in separate tabs with labels that say what they count.

### Correct denominators

The approval rate is `approvals / (approvals + denials)` over **decided** petitions only.
Pending or withdrawn cases are not in the hub, so a rate over "filed" petitions would be
wrong. The app also shows a Wilson 95% interval because a 100% rate on 3 petitions and a
100% rate on 3,000 petitions are not equally informative.
Code: `src/visalens/analytics/company.py` (`approval_rate`, `wilson_interval`).

### Entity resolution: why "one company" is hard

USCIS publishes the most common spelling of the employer name per tax ID per year, plus
the **last four digits** of the tax ID. The same company therefore shows up as
`COGNIZANT TECH SOLNS US` one year and `COGNIZANT TECHNOLOGY SOLUTIONS US` the next. Left
alone, the model would see one employer "stop" filing and another "start".

VisaLens resolves names in three layers:

1. **Normalization** (`data/employer_names.py`): decode HTML entities, upper-case, strip punctuation and legal
   suffixes (INC, LLC, CORP…), expand common abbreviations, drop stopwords like AND/OF,
   and join initials (`J P MORGAN` → `JP MORGAN`).
2. **Clustering inside USCIS** (`data/entity_matching.py::cluster_uscis_names`): two keys
   are merged with union-find when they share a first token and a fuzzy similarity of at
   least 90 *and* the same dominant tax-ID suffix, or a similarity of at least 92 *and*
   any shared tax-ID suffix and state. The second rule catches typos in the tax-ID column
   itself (Microsoft Corporation appears under more than a dozen suffixes). A third rule
   joins a full name from FY2022 onward to its 34-character cut spelling from older files
   when the tax-ID suffix matches.
3. **DOL → USCIS linking** (`match_employers`): exact normalized name, then the
   34-character cut name in the same state, otherwise a fuzzy match within the same state
   that must be corroborated by the FEIN last four digits.

The precision/recall trade-off is deliberate: a missed merge splits a company's history
(the app still shows both, and says so), while a wrong merge would show one company's
record under another's name, which is worse for a user.

### Storage

Raw files → cleaned parquet (`data/interim`, `data/processed`, not committed) → small
pre-aggregated parquet tables (`data/app`, committed). The app opens them as DuckDB
views, so a search runs SQL over columnar files without loading everything into memory.

## 3. Avoiding leakage

Leakage means the model sees information at training time that it would not have at
prediction time. Three places it can sneak in here, and what the code does:

- **Features**: every feature for origin year *t* is computed from years ≤ *t* only. The
  industry code is taken "as of" *t* (`industry_as_of`), not from the employer's whole
  history. `tests/test_features.py` changes future rows and asserts that past features
  do not change.
- **Splits**: rows are grouped by origin year. Validation and test always use later
  origins than training (`models/splits.py`, `assert_no_temporal_overlap`).
- **Model selection**: hyperparameters and the decision threshold are chosen on
  validation origins (2021–2023). The test origins (2024, 2025) are scored once, at the
  end, by a model trained only on earlier origins.

A random K-fold split would let the model train on 2024 and validate on 2021, which
inflates scores because the future "leaks" into the past.

## 4. Models and why they are compared

| Model | Why it is here |
|---|---|
| "Filed last year" rule | the obvious heuristic; anything worse is useless |
| "Active 2 of last 3 years" rule | a slightly smarter heuristic |
| Logistic regression | interpretable linear model; features are log-scaled |
| Random forest | non-linear, robust, little tuning |
| XGBoost | gradient boosting, usually strongest on tabular data |

Selection rule (decided before looking at test results): any model within 0.002 PR-AUC
of the best validation score is a candidate; logistic regression wins if it is a
candidate (simplest), otherwise the candidate with the lowest log loss wins.

## 5. Metrics, and which ones matter

- **PR-AUC (average precision)**: area under precision–recall. The positive class is
  about 30% of rows, so PR-AUC is more informative than accuracy. A random model scores
  roughly the positive rate.
- **ROC-AUC**: probability that a random positive is ranked above a random negative.
- **Brier score**: mean squared error of the probability. Lower is better.
- **Calibration / ECE**: when the model says 70%, does it happen about 70% of the time?
  This matters because the app shows the probability itself, not just a ranking.
- **Precision, recall, F1, confusion matrix** at a threshold chosen on the last training
  origin (maximizing F1). The threshold is only used for these metrics; the app shows
  probabilities.
- **Bootstrap confidence intervals**: resampling the test rows shows how much a metric
  could move by chance.

## 6. Interpretability

- **Global**: mean absolute SHAP value per raw feature (one-hot industry columns are
  summed back into one feature). Shown on the Methodology page.
- **Local**: for each employer, the three features that pushed its score up or down the
  most, phrased in plain English with the employer's actual values.
- SHAP explains the *model*, not the world. "Filed in each of the last 3 years" raising
  the score is a predictive association, not a cause, and the app says so.

## 7. What the app refuses to show

- No forecast when the employer is outside the population the model was trained on (no
  initial filings in the last three years).
- A "limited history" tag for employers with one active year, where test ROC-AUC is
  clearly lower.
- "% of new hires sponsored" is always marked unavailable: no public source has employer
  headcount by hire date.
- Sponsorship intensity (petitions per employee) is shown only as a proxy when a PERM
  record gives an employee count.

## 8. Ways to extend it

See `docs/roadmap.md`. The most valuable next steps are an occupation-level model
(LCA data is already loaded), and a labelled sample to measure entity-matching
precision and recall.
