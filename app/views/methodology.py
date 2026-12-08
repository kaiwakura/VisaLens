"""Methodology: data, processing, model, evaluation and limitations."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import ui
from ui import ACCENT, get_store, style_fig

from visalens.config import get_paths

MODEL_NAMES = {
    "baseline_filed_last_year": "Baseline: filed last year",
    "baseline_active_2_of_3_years": "Baseline: active 2 of last 3 years",
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "xgboost": "XGBoost",
}


store = get_store()
meta = store.meta
metrics = meta.get("model_metrics")

st.markdown("# How VisaLens works")
st.markdown(
    """
**In plain words.** Each company page starts with ICE's records of international
students who worked there on CPT internships and OPT / STEM OPT. Then come a Career
Compatibility grade from Department of Labor H-1B job filings, an H-1B Sponsorship
Outlook from a machine learning model (XGBoost) trained on USCIS and Department of Labor
records, and green card applications filed for former F-1 students. Nothing here predicts
whether *you* will be hired or whether a company accepts CPT or OPT today.

The rest of this page is the technical methodology: data, processing, model training and
evaluation, grading rules and limitations.
"""
)
st.markdown("## Technical methodology")
st.markdown(
    "VisaLens combines official public data on employer-sponsored immigration filings with "
    "a supervised model of whether an employer keeps filing. This page explains what the "
    "data can and cannot support, how the model was built, and how well it performs on "
    "years it never saw during development. Full technical documentation is in the "
    "project's `docs/` folder on GitHub."
)

st.markdown("## 1. Data sources")
SOURCES = [
    (
        "USCIS H-1B Employer Data Hub",
        meta["uscis_years"],
        "Workers on H-1B petitions by employer, decision year and petition type",
        "Petition statistics, approval rates, model features and labels",
    ),
    (
        "DOL OFLC LCA disclosure data",
        "FY2014+",
        "Every Labor Condition Application: job title, occupation, wage, worksite",
        "Occupation, title, salary and location breakdowns; model features",
    ),
    (
        "DOL OFLC PERM disclosure data",
        "FY2014+",
        "Permanent labor certification cases",
        "Green card sponsorship statistics; model features",
    ),
    (
        "NCES CIP 2020 to SOC 2018 crosswalk",
        "2020",
        "Occupations each academic program prepares students for",
        "Major filter",
    ),
    (
        "BLS SOC 2010 to SOC 2018 crosswalk",
        "2018",
        "Mapping between the two occupation code versions DOL has used",
        "Comparing occupations across FY2014-FY2026",
    ),
    (
        "O*NET 31.0 (CC BY 4.0)",
        "31.0",
        "Occupation titles and reported job titles",
        "Job title filter",
    ),
    (
        "ICE SEVP top-200 employer lists",
        "2017-2019, 2024; OPT 2003-2019 cumulative",
        "Top 200 CPT and OPT/STEM OPT employers of F-1 students",
        "International Student Employment section and tab",
    ),
    (
        "ICE SEVIS by the Numbers",
        "2024",
        "National OPT, STEM OPT and CPT totals",
        "National context",
    ),
    (
        "DHS STEM Designated Degree Program List",
        "2024",
        "CIP codes eligible for STEM OPT",
        "STEM OPT eligibility of a major",
    ),
]
st.table(
    pd.DataFrame(SOURCES, columns=["Source", "Coverage", "Contents", "Used for"]).set_index(
        "Source"
    )
)
loaded = ", ".join(s.upper() for s in meta.get("sources_available", []))
st.markdown(f"Loaded in this build: **{loaded}**.")

st.markdown("## 2. Processing and employer matching")
st.markdown(
    """
- **Validation.** Each raw file is checked for the expected columns, fiscal year and
  measure names before use; unexpected schemas stop the pipeline instead of producing
  silently wrong numbers.
- **Name normalization.** Employer names are upper-cased, stripped of punctuation and
  legal suffixes (Inc, LLC, Corp...), and common abbreviations are expanded (SVCS →
  SERVICES). Words that distinguish sibling companies are kept, so *Amazon.com Services*
  and *Amazon Web Services* remain separate employers.
- **Spelling variants within USCIS.** USCIS spells some petitioners differently across
  years, and cut names to 34 characters until FY2021. Variants are merged only when they
  share a tax-ID suffix *and* have nearly identical names (or the same name after that
  34-character cut). Without this, a renamed spelling would look like an employer that
  stopped filing.
- **Linking DOL to USCIS.** The agencies share no identifier, so records are linked at the
  employer level: exact normalized names (also after the USCIS 34-character cut, within
  the same state), or near-identical names in the same state whose employer tax-ID
  suffixes agree. Uncertain cases are left unlinked rather than merged.
  No petition or person is ever matched across agencies.
"""
)

st.markdown("## 3. Prediction task")
st.markdown(
    """
**Question:** *Will this employer have at least one initial-employment H-1B worker decided
by USCIS next fiscal year?* Initial employment covers new employment, new concurrent
employment, and change of employer, i.e. workers joining the employer.

- **Who is scored:** employers with at least one initial-employment decision in the last
  three fiscal years. Others are outside the modelled population and get no forecast.
- **Label:** observed from the next year's USCIS data. Because the Data Hub lists every
  employer with a decision, absence is a confirmed zero (with the caveat that an
  unrecognized renaming would also look like a zero).
- **Features** use only data available at the end of the origin year: recent and lagged
  volumes, multi-year trends, consistency (streaks, active years), approval/denial rates,
  the mix of new employment vs. transfers, continuing-employment workload, and industry
  as last reported. When DOL files are loaded, the model also uses the employer's Labor
  Condition Applications decided that year (positions for new hires or transfers, total
  positions, occupations, wages, worksites) and PERM cases. LCAs are filed months before
  the petitions they support, which makes them the strongest signal in the model.
"""
)

st.markdown("## 4. Training and evaluation")
if not metrics:
    st.info("Model metrics are not available in this build.")
else:
    st.markdown(
        f"""
Rows are (employer, origin year) pairs. Models are compared with **expanding-window
temporal validation**: for each validation year, train on every earlier origin and score
that year. Hyperparameters are chosen by mean validation PR-AUC over origins
{", ".join(str(y) for y in metrics["cv_validation_origins"])}. The test origins
{", ".join(str(y) for y in metrics["test_origins"])} were not used for any choice; each
is scored once by a model trained on all earlier origins. Preprocessing (imputation,
scaling, one-hot encoding) is fitted inside each training fold only.
"""
    )
    rows = []
    for origin, entry in metrics["test"].items():
        for key, label in MODEL_NAMES.items():
            if key in entry:
                m = entry[key]
                rows.append(
                    {
                        "Test origin": f"FY{origin} → FY{int(origin) + 1}",
                        "Model": label,
                        "ROC-AUC": m["roc_auc"],
                        "PR-AUC": m["pr_auc"],
                        "Brier": m["brier"],
                        "Log loss": m["log_loss"],
                        "F1": m["f1"],
                        "Precision": m["precision"],
                        "Recall": m["recall"],
                        "Accuracy": m["accuracy"],
                        "ECE": m["ece"],
                    }
                )
    results = pd.DataFrame(rows)
    st.markdown("#### Held-out test results")
    st.dataframe(
        results,
        hide_index=True,
        width="stretch",
        column_config={
            c: st.column_config.NumberColumn(format="%.3f")
            for c in results.columns
            if c not in ("Test origin", "Model")
        },
    )
    final = metrics["final_model"]
    st.markdown(
        f"**Selected model: {MODEL_NAMES.get(final, final)}** "
        f"(parameters {metrics['final_params']}). Selection rule: highest validation PR-AUC, "
        "with the simpler model preferred when within 0.002. Both baselines use the same "
        "data and are scored identically; their probabilities are the observed rates for "
        "each rule outcome in the training years."
    )
    st.caption(
        "ROC-AUC: ranking quality (0.5 = random). PR-AUC: precision-recall trade-off, "
        "compare with the positive rate. Brier and log loss: probability accuracy "
        "(lower is better). ECE: average gap between predicted and observed rates. "
        "F1/precision/recall use a threshold chosen on the last training year."
    )

    last_origin = max(metrics["test"])
    rel = metrics["test"][last_origin].get(final, {}).get("reliability")
    if rel:
        rel = pd.DataFrame(rel)
        fig = go.Figure()
        fig.add_scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line=dict(dash="dash", color="#999"),
            name="Perfect calibration",
        )
        fig.add_scatter(
            x=rel["mean_predicted"],
            y=rel["observed_rate"],
            mode="lines+markers",
            marker=dict(size=(rel["n"] / rel["n"].max() * 20 + 5)),
            name=MODEL_NAMES.get(final, final),
            line=dict(color=ACCENT),
        )
        fig.update_layout(xaxis_title="Predicted probability", yaxis_title="Observed rate")
        fig.update_xaxes(tickformat=".0%")
        fig.update_yaxes(tickformat=".0%")
        style_fig(fig, f"Calibration on test origin FY{last_origin}", 380)
        fig.update_layout(hovermode="closest")
        st.plotly_chart(fig, width="stretch", config=ui.CHART_CONFIG)
    cal = metrics.get("calibration_check", {}).get(final)
    if cal:
        st.markdown(
            f"**Calibration.** On validation, isotonic recalibration changed the Brier score "
            f"from {cal['raw']['brier']:.4f} to {cal['isotonic']['brier']:.4f}, so the "
            f"deployed model uses {'calibrated' if cal['use_calibration'] else 'raw'} "
            "probabilities."
        )
    no_dol = metrics.get("test_xgboost_without_dol")
    if no_dol:
        st.markdown("#### Do the DOL features help? (test origins, XGBoost)")
        rows = [
            {
                "Test origin": f"FY{o}",
                "PR-AUC, USCIS features only": no_dol[o]["pr_auc"],
                "PR-AUC, with DOL features": metrics["test"][o]["xgboost"]["pr_auc"],
                "ROC-AUC, USCIS features only": no_dol[o]["roc_auc"],
                "ROC-AUC, with DOL features": metrics["test"][o]["xgboost"]["roc_auc"],
            }
            for o in no_dol
        ]
        st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
    abl = metrics.get("feature_group_ablation")
    if abl:
        st.markdown("#### Feature group ablation (validation, XGBoost)")
        st.dataframe(
            pd.DataFrame(abl).T.rename_axis("Feature groups").reset_index(),
            hide_index=True,
            width="stretch",
        )

imp_path = get_paths().artifacts / "global_importance.csv"
if imp_path.exists():
    imp = pd.read_csv(imp_path, index_col=0).head(12)
    fig = go.Figure(
        go.Bar(
            x=imp["mean_abs_shap"][::-1], y=imp.index[::-1], orientation="h", marker_color=ACCENT
        )
    )
    style_fig(fig, "Global feature importance (mean |SHAP|, log-odds)", 420)
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(showgrid=True, gridcolor="#EEF0F3")
    fig.update_yaxes(showgrid=False)
    st.markdown("## 5. Explainability")
    st.markdown(
        "Each forecast lists its largest SHAP contributions: how much each feature pushed "
        "that employer's log-odds above or below the average. SHAP describes what the model "
        "learned from historical correlations; it does not mean a factor *causes* future "
        "filing."
    )
    st.plotly_chart(fig, width="stretch", config=ui.CHART_CONFIG)


st.markdown("## 6. Company grades")
st.markdown(
    """
Each company page shows four separate results, in this order: international student
employment, career compatibility, the H-1B sponsorship outlook and green card
sponsorship. They answer different questions and are never combined into one score.

**International student employment (no letter).** ICE's lists of the top 200 employers of
F-1 students on **CPT** and on **OPT and STEM OPT**, for 2017, 2018, 2019 and 2024, plus a
cumulative 2003-2019 OPT list. The page shows the latest count, the company's rank in the
list and every year it was listed. ICE published no lists for 2020-2023, and a year a
company is not listed is unknown, so neither is ever shown as zero. The cumulative list is
shown on its own and never added to the yearly counts. Status: on a 2024 list (recent),
older lists only, or not listed. Public lists cover too few employers for an A to F scale,
and this is past employment, not a statement that a company accepts CPT or OPT today.

**H-1B sponsorship outlook (A to F).** A letter for the calibrated forecast in section 3. The
bands follow what the probability means in plain words, so a 49% forecast reads as "could
go either way", not as a failing mark:
"""
)
st.dataframe(
    pd.DataFrame(
        [
            ("A", "Very likely to keep filing", "85% or more"),
            ("B", "Likely to keep filing", "65% to 85%"),
            ("C", "Could go either way", "40% to 65%"),
            ("D", "Less likely to keep filing", "15% to 40%"),
            ("F", "Unlikely to keep filing", "Under 15%"),
            ("N/A", "Not scored", "No new H-1B petitions in the last three years"),
        ],
        columns=["Grade", "Label", "Forecast"],
    ),
    hide_index=True,
    width="stretch",
)
st.markdown(
    """
**Green card sponsorship (no letter).** DOL PERM cases for workers with a bachelor's,
master's or doctoral degree who were on an F-1 student visa when the case was filed
(FY2015-FY2024; the newest form no longer records this). These are sponsorship filings,
not finished green cards, and not a share of students hired. FY2022 or later counts as
recent.

**Career compatibility (A to F).** No public source reports internships by field, so this
grade uses the company's certified H-1B LCAs in the last three fiscal years for the
occupations linked to the selected major (NCES CIP-SOC crosswalk) or job title (O*NET).
It adds three parts:

- **Focus (0.5 to 3 points):** the lower 95% Wilson bound of the share of the company's
  filings in those occupations (25%+ = 3, 10%+ = 2, 3%+ = 1). The lower bound keeps a
  handful of filings from earning a high share.
- **Volume (0.5 to 2 points):** the company's percentile among all employers filing for
  the same occupations (top 10% = 2, top 40% = 1). A percentile works for rare and common
  jobs alike, and stops rewarding size past the top decile.
- **Consistency (0 to 1 point):** filings in all three years = 1, two years = 0.5.

A needs 5+ points, a filing in the latest year and at least 10 relevant filings; B 4+;
C 3+; otherwise D. F means none of its filings were in these occupations. Companies with
fewer than 10 filings in the period are N/A. In an audit on data scientist occupations,
large employers did not dominate the A grades, and small employers rarely reached A.

None of these grades is anyone's chance of a job offer, sponsorship or visa.
"""
)

st.markdown("## 7. Limitations")
st.markdown(
    """
- **Not an individual probability.** The forecast is about an employer filing at least one
  initial H-1B petition. It says nothing about whether any particular applicant will be
  hired, sponsored or approved.
- **Policy shocks.** Rules can change abruptly (for example the September 2025 proclamation
  imposing a $100,000 payment on certain new H-1B petitions, later litigated). A model
  trained on earlier years cannot anticipate such changes. DOL filings help because they
  arrive months before petitions, but large policy changes can still move performance.
- **Counts are workers on decided petitions,** not distinct people or hires; a worker can
  appear in more than one petition, and petitions decided in a year may have been filed
  the year before.
- **Employer identity is approximate.** Names and partial tax IDs are the only
  identifiers. Subsidiaries are shown separately, and some links are missed on purpose.
- **LCA ≠ petition.** Certified LCAs show intent and job details, not approvals.
- **PERM ≠ green card.** A certified PERM is the first of several steps.
- **OPT/CPT data is not employer sponsorship** and is only published for top-200 employers,
  for 2017-2019 and 2024.
- **Share of new hires sponsored is not computable** from public data and is never shown.

VisaLens is an educational portfolio project. It is not legal or immigration advice.
"""
)

ui.footer()
