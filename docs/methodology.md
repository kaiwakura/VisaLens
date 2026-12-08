# VisaLens methodology

All numbers below come from `artifacts/metrics.json`, written by
`python -m visalens.models.train` on the USCIS + DOL build of 2026-12-06. Re-running the
pipeline regenerates them; if they differ from this page, the JSON file is the source of
truth.

## 1. Prediction task

- **Unit:** employer entity × origin fiscal year *t*.
- **Eligible rows:** employers with at least one initial H-1B worker decision (approved or
  denied) in *t − 2 … t*. Employers outside that window are not scored.
- **Label:** 1 if the employer has at least one initial-employment worker decision in
  *t + 1*. Initial = new employment + new concurrent + change of employer.
- **Origins:** 2016–2025 labelled (705,361 rows), 2026 scored for the FY2027 forecast
  (77,702 employers). The positive rate is 0.26–0.34 per origin.

The prediction is about an **employer's filing activity**. It is not the probability
that any person is hired, sponsored, selected in the lottery or approved.

## 2. Features (34, USCIS + DOL build)

All features at origin *t* use data from years ≤ *t* only.

| Group | Examples |
|---|---|
| Initial-petition history | workers in *t*, *t − 1*, *t − 2*; 3-year mean; 1-year change; 3-year trend; active years; streak; years since first seen and since last initial filing |
| Mix and outcomes | 3-year denial rates (initial, continuing); new-employment and change-of-employer shares; initial-to-continuing ratio |
| Continuing petitions | workers in *t*; 3-year mean |
| DOL LCA (H-1B only, linked employers) | cases, positions, positions for new hires or transfers, cases in the July–September quarter, distinct occupations, worksite states, certified and withdrawn shares, computer-occupation share, wage level I–II share, H-1B-dependent flag, median offered wage |
| DOL PERM | cases, certifications |
| Industry | 2-digit NAICS sector as reported up to *t* |

LCA and PERM features for origin *t* use DOL decisions in fiscal year *t* and earlier,
which are public by the time the FY*t*+1 forecast is made. DOL files go back to FY2014,
so the first origin stays 2016. Years outside the files' coverage are left missing,
never zero, and the new-hire position count is missing before FY2017 because older files
do not break positions down by type.

**Linking DOL to USCIS employers.** DOL employer names are normalized the same way as
USCIS names (after decoding HTML entities such as `&AMP;`) and matched to USCIS entities
exactly. USCIS files before FY2022 cut names at 34 characters, so a long DOL name also
matches the cut version of itself when the employer is in the same state. A fuzzy match (same first word, same
state, token-sort similarity ≥ 94) is accepted only when the tax-ID suffixes also agree;
DOL files carry the tax ID only from FY2024, so employers seen only in older files can
link by exact name alone. 97.3% of H-1B LCA cases link to a USCIS employer (95.3% in
FY2014, 98.7% in FY2024): exact name 96.6%, cut name 0.3%, exact name with a different
tax-ID suffix 0.3%, fuzzy 0.1%. 70–87% of PERM cases link per year (79.6% overall);
unlinked PERM cases are mostly employers that never filed an H-1B petition. A 20-pair
spot check of fuzzy links found no wrong links. Known misses are employers that use a
different name in each source, such as IBM ("INTERNATIONAL BUSINESS MACHINES" in DOL
files) and several universities; no alias table is used yet.

## 3. Validation protocol

- **Model selection:** expanding-window folds with validation origins 2021, 2022 and
  2023. Each fold trains on all origins before the validation origin.
- **Test:** rolling origins 2024 and 2025. For each test origin *T*, the selected
  configuration is refitted on all origins < *T* and scored once on *T*. Test rows are
  never used for hyperparameters, thresholds or model choice.
- **Threshold:** for precision, recall, F1 and the confusion matrix, the threshold that
  maximizes F1 on the last training origin is used. The app shows probabilities, not
  classes.
- **Uncertainty:** 95% bootstrap intervals (resampling test rows).
- **Leakage checks:** every fold asserts that no training origin is at or after the
  validation origin, and a test confirms that changing future data never changes past
  features. Data for fiscal year *t* is published a few months after *t* ends, so a
  forecast for *t + 1* can be made early in *t + 1*, not before.

## 4. Results

### Validation (mean of the 3 folds)

| Model | Selected params | PR-AUC | ROC-AUC | Log loss | Brier |
|---|---|---|---|---|---|
| Rule: filed last year | — | 0.446 | 0.702 | 0.547 | 0.185 |
| Rule: active 2 of last 3 years | — | 0.500 | 0.732 | 0.521 | 0.171 |
| Logistic regression | C = 0.01 | 0.798 | 0.867 | 0.402 | 0.125 |
| Random forest | 200 trees, depth 16, min leaf 20 | 0.817 | 0.878 | 0.383 | 0.119 |
| **XGBoost** | 500 trees, depth 5, lr 0.05, min child weight 1 | **0.821** | **0.880** | **0.379** | **0.117** |

Selection rule (fixed in advance): models within 0.002 PR-AUC of the best are candidates;
logistic regression wins if it is a candidate, otherwise the lowest log loss wins.
Logistic regression was 0.023 behind and random forest 0.004 behind, so XGBoost was
selected.

### Held-out test

| Test origin (forecast year) | Model | ROC-AUC (95% CI) | PR-AUC (95% CI) | Brier | ECE | F1 |
|---|---|---|---|---|---|---|
| 2024 (FY2025) | Rule: filed last year | 0.690 | 0.433 | 0.188 | 0.003 | 0.586 |
| 2024 (FY2025) | Rule: active 2 of 3 | 0.731 | 0.499 | 0.172 | 0.001 | 0.629 |
| 2024 (FY2025) | Logistic regression | 0.867 | 0.798 | 0.124 | 0.012 | 0.715 |
| 2024 (FY2025) | Random forest | 0.880 | 0.819 | 0.117 | 0.014 | 0.735 |
| 2024 (FY2025) | **XGBoost** | **0.882 (0.879–0.884)** | **0.822 (0.818–0.827)** | **0.116** | 0.009 | 0.739 |
| 2025 (FY2026) | Rule: filed last year | 0.676 | 0.429 | 0.194 | 0.013 | 0.576 |
| 2025 (FY2026) | Rule: active 2 of 3 | 0.727 | 0.501 | 0.175 | 0.007 | 0.628 |
| 2025 (FY2026) | Logistic regression | 0.877 | 0.806 | 0.123 | 0.017 | 0.721 |
| 2025 (FY2026) | Random forest | 0.891 | 0.830 | 0.115 | 0.025 | 0.754 |
| 2025 (FY2026) | **XGBoost** | **0.894 (0.892–0.897)** | **0.836 (0.831–0.840)** | **0.112** | 0.019 | 0.759 |

XGBoost confusion matrix, 2025 origin (threshold 0.385): TN 43,942 · FP 5,898 ·
FN 5,392 · TP 17,773 (precision 0.751, recall 0.767, accuracy 0.845).

### Do the DOL features help? Yes.

Same rows, same origins, same selection rule; the only change is adding the DOL features.

| Test origin | XGBoost PR-AUC, USCIS only | XGBoost PR-AUC, USCIS + DOL | ROC-AUC, USCIS only → + DOL | Brier |
|---|---|---|---|---|
| 2024 (FY2025) | 0.768 (0.763–0.772) | **0.822 (0.818–0.827)** | 0.842 → 0.882 | 0.135 → 0.116 |
| 2025 (FY2026) | 0.748 (0.743–0.754) | **0.836 (0.831–0.840)** | 0.829 → 0.894 | 0.144 → 0.112 |

The confidence intervals do not overlap. The FY2026 test year was harder than FY2025 for
the USCIS-only model and is now the easier one: LCAs are filed months before petitions
are decided, so they show a change in hiring plans (for example after the September 2025
proclamation adding a $100,000 fee to certain new H-1B petitions) sooner than petition
history can. That explanation is plausible, not tested.

### Performance by filing history (XGBoost, 2025 origin)

| Active years in history | Rows | Positive rate | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| 1 | 30,115 | 0.14 | 0.83 (0.70 USCIS only) | 0.60 (0.34) |
| 2–3 | 19,205 | 0.29 | 0.85 (0.75) | 0.76 (0.60) |
| 4+ | 23,685 | 0.57 | 0.88 (0.82) | 0.91 (0.87) |

The DOL features help most where USCIS history is thinnest: employers with one active
year nearly double their PR-AUC.

The app labels forecasts by these segments (limited / moderate / established history),
so users can see when a score rests on little data.

### Calibration

Isotonic recalibration (fitted on a later origin than the model) made every model worse
on validation (XGBoost Brier 0.1178 → 0.1196, ECE 0.0095 → 0.0355), so raw probabilities
are used. Test ECE for XGBoost was 0.009 (2024) and 0.019 (2025). Reliability tables
are on the Methodology page and in notebook 03.

### Feature-group ablation (validation PR-AUC)

| Features | PR-AUC | ROC-AUC |
|---|---|---|
| USCIS history only | 0.773 | 0.846 |
| + DOL LCA | 0.820 | 0.879 |
| + DOL PERM | 0.820 | 0.880 |
| + industry | 0.821 | 0.880 |

LCA features carry almost all of the gain. PERM adds 0.0001 PR-AUC, which is noise; the
two PERM features are kept because they cost nothing and the app shows PERM history
anyway.

### Global SHAP importance (mean |SHAP|, log-odds)

`lca_new_hire_workers` 0.58 · `lca_workers` 0.46 · `lca_median_wage` 0.18 ·
`init_mean_3y` 0.17 · `lca_q4_cases` 0.16 · `lca_cases` 0.14 · `lca_distinct_soc` 0.12 ·
`init_t` 0.10 · `lca_withdrawn_share` 0.09.

LCA positions for new hires or transfers are the strongest single signal. That makes
sense: an LCA for a new hire is filed before the petition the label counts.

## 5. Secondary task: filing volume

Notebook 05 compares an XGBoost Tweedie regressor with persistence forecasts on the 2025
origin. With the DOL features it beats both persistence forecasts overall (MAE 1.33 vs
1.56 workers, RMSE log1p 0.43 vs 0.59–0.61, Spearman 0.66 vs 0.56, total within 1%), but
is still worse than "same as last year" for employers averaging 25+ workers a year
(MAE 40 vs 37). It is not shipped yet; see the notebook for the full table.

## 6. Entity resolution

241,596 normalized USCIS employer keys collapse to 222,141 entities (19,455 spelling
variants merged). Rules are described in `docs/learning_guide.md` §2 and tested in
`tests/test_entity_matching.py`. Precision and recall of the merges have not been
measured against a labelled sample; that is on the roadmap.

## 7. Company page results

Each company page shows four separate results, in this order: international student
employment, career compatibility, the H-1B sponsorship outlook and green card
sponsorship. They answer different questions and are never combined. Code:
`src/visalens/analytics/students.py` and `src/visalens/analytics/grades.py`; tests:
`tests/test_students.py` and `tests/test_grades.py`.

**International student employment (no letter, shown first).** ICE's top-200 employer
lists for CPT and for OPT/STEM OPT, calendar 2017, 2018, 2019 and 2024, plus the
cumulative 2003–2019 OPT list. For each program the page shows the latest count, the
company's rank and every year it was listed; the Student Employment tab charts the
yearly counts. Rules:

- Only published list years are shown. 2020–2023 (no lists) and years the company is
  not listed have no bar and are labelled, never drawn as zero.
- The cumulative list is shown separately and never added to yearly counts.
- When ICE lists one company under two names in a year (3 employers, e.g. "SAP" and
  "SAP America, Inc"), the counts are summed: each student has one employer name in SEVIS.
- OPT and STEM OPT are shown side by side, not added: a student can hold both in a year.
- Status: on a 2024 list (recent), older lists only, or not listed. The lists show past
  employment, not whether a company accepts CPT or OPT today, and cover too few employers
  for a letter grade.
- National SEVIS by the Numbers totals (2007–2024) are shown as context only. They count
  authorizations nationwide and are not compared with a company's counts.

**H-1B sponsorship outlook (A–F)** turns the calibrated forecast from section 1 into a
letter. Bands describe the probability in plain words, so a mid-range forecast does not read as a
failure:

| Grade | Card label | Full label | Forecast | Employers scored for FY2027 |
|---|---|---|---|---|
| A | Very strong | Very likely to keep filing | ≥ 85% | 7,837 |
| B | Strong | Likely to keep filing | 65–85% | 6,120 |
| C | Moderate | Could go either way | 40–65% | 8,001 |
| D | Weak | Less likely to keep filing | 15–40% | 16,884 |
| F | Very weak | Unlikely to keep filing | < 15% | 38,860 |
| N/A | Not scored | Not scored | no initial petitions in the last 3 FYs | – |

**Green card sponsorship (no letter).** PERM cases for bachelor's, master's or doctoral
degree holders on F-1 status when filed, FY2015–FY2024 (later forms drop the field).
FY2022+ is recent. These are sponsorship filings, not completed green cards, and not a
share of students hired. 17,475 employers have at least one.

**Career compatibility (A–F).** No public source reports internships by field, so the
grade uses certified H-1B LCAs in the last three fiscal years (FY2024–FY2026) for the
occupations linked to the selected major (CIP-SOC crosswalk) or job title (O*NET):

- Focus, 0.5–3 points: lower 95% Wilson bound of the share of the employer's LCAs in
  those occupations (≥ 25% = 3, ≥ 10% = 2, ≥ 3% = 1).
- Volume, 0.5–2 points: percentile among all employers filing for those occupations
  (≥ 90th = 2, ≥ 60th = 1).
- Consistency, 0–1 point: filings in all three years = 1, in two = 0.5.

A needs ≥ 5 points, a filing in the latest year and ≥ 10 relevant LCAs; B ≥ 4; C ≥ 3;
otherwise D. F means no relevant LCAs; fewer than 10 LCAs in total is N/A. The Wilson
bound stops small samples from earning a high share, and the percentile caps the reward
for size. In an audit on data scientist occupations, 0.8% of employers with 10–29 LCAs
got an A, against 15% of those with 1,000+, and large employers mostly landed in B and C.

None of the grades is an individual's chance of a job offer, sponsorship or visa.

## 8. Known limitations

- USCIS counts are workers on petitions with a **first decision** in the fiscal year,
  not filings, lottery registrations or hires.
- The hub reports the employer that filed; staffing firms and end clients are not
  distinguished.
- Only the last four tax-ID digits are public, so some distinct employers with similar
  names and colliding suffixes could be merged, and some subsidiaries stay split.
- Policy shocks (fees, lottery rule changes) are not in the features.
- DOL employer links are name-based (FEIN digits appear only from FY2024), so a few
  LCAs may attach to the wrong same-named employer in another state's entity.
- DOL switched from SOC 2010 to SOC 2018 codes in FY2021–FY2023. Old codes are mapped to
  2018 codes with the BLS crosswalk before features and app tables are built. When a 2010
  code was split, it goes to the 2018 code most employers used after the switch, so a
  few occupations are approximate before FY2023.
