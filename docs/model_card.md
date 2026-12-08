# Model card: VisaLens employer filing forecast

## Model

- **Type:** XGBoost binary classifier (`artifacts/model.joblib`), 500 trees, max depth 5,
  learning rate 0.05, min child weight 1, seed 42. No post-hoc calibration.
- **Output:** probability that an employer has at least one initial-employment H-1B
  worker decision by USCIS in the next fiscal year.
- **Trained on:** USCIS H-1B Employer Data Hub plus DOL LCA and PERM disclosure data
  (FY2014–FY2026) linked to USCIS employers, origins 2016–2025 (705,361 employer-years),
  34 features.
- **Version:** USCIS + DOL build, 2026-12-06. Scores FY2027 for 77,702 employers.

## Intended use

- Helping students and job seekers see whether an employer's H-1B sponsorship is
  consistent and recent, alongside the historical numbers it is based on.

## Out of scope

- Estimating any individual's chance of a job offer, sponsorship, lottery selection or
  approval.
- Immigration or legal advice.
- Ranking employers for any decision about workers.

## Evaluation

Rolling-origin test on origins never used for selection (details in
`docs/methodology.md`):

| Test origin | ROC-AUC | PR-AUC | Brier | ECE | Best rule baseline PR-AUC |
|---|---|---|---|---|---|
| 2024 → FY2025 | 0.882 | 0.822 | 0.116 | 0.009 | 0.499 |
| 2025 → FY2026 | 0.894 | 0.836 | 0.112 | 0.019 | 0.501 |

The same model without DOL features scored PR-AUC 0.768 and 0.748 on these rows.
Performance falls for employers with a single active year (ROC-AUC 0.83, PR-AUC 0.60 on
the 2025 origin, against a 14% positive rate), and the app tags those forecasts as
"limited history".

## Interpretability

TreeSHAP attributions per employer (top three factors shown in plain English) and
global mean |SHAP|. Attributions describe the model's associations, not causes.

## Ethical considerations and risks

- **Misreading as personal odds.** Mitigated by wording next to every forecast and on
  the Methodology page.
- **Entity-matching errors** can attach the wrong history to a name, and DOL filings are
  linked by name (tax-ID digits only appear in DOL files from FY2024). Merged name
  variants are listed on every employer page so users can check.
- **Feedback effects.** If many users avoid low-scored employers, small sponsors could
  be disadvantaged. The forecast grade is labelled as a company forecast, not hiring odds,
  and sits next to the historical numbers it is based on.
- **Distribution shift.** Policy changes (e.g. the 2025 fee proclamation) can make
  history less predictive. The model should be re-evaluated whenever a new fiscal year
  is published.

## Refresh

Re-run `make pipeline` when USCIS or DOL publish a new fiscal year, check that test metrics
remain above the rule baselines, and update this card.
