"""Student-friendly wording for the app: forecast factors and a short glossary.

The model's own feature labels (``visalens.models.explain.FEATURE_TEXT``) stay the
technical reference; these are display labels for the same features.
"""

from __future__ import annotations

import re

# feature -> plain label. "Last year" is the model's latest origin year.
PLAIN_FACTORS: dict[str, str] = {
    "init_t": "New H-1B hires and transfers last year",
    "init_t1": "New H-1B hires and transfers two years ago",
    "init_t2": "New H-1B hires and transfers three years ago",
    "init_mean_3y": "New H-1B hires and transfers per year (3-year average)",
    "init_change_1y": "Change in new H-1B hires from the year before",
    "init_trend_3y": "3-year trend in new H-1B hires",
    "init_active_years_3y": "Years with new H-1B hires, out of the last 3",
    "init_active_years_all": "Years with new H-1B hires since 2014",
    "init_active_share_all": "Share of years with new H-1B hires",
    "init_streak": "Years in a row with new H-1B hires",
    "years_since_first_seen": "Years since its first H-1B record",
    "years_since_last_initial": "Years since its last new H-1B hire",
    "init_denial_rate_3y": "Denial rate for new H-1B petitions (3 years)",
    "cont_denial_rate_3y": "Denial rate for H-1B extensions (3 years)",
    "cont_t": "H-1B extensions for current employees last year",
    "cont_mean_3y": "H-1B extensions per year (3-year average)",
    "new_employment_share_3y": "Share of new H-1B petitions for brand-new jobs",
    "change_employer_share_3y": "Share of new H-1B petitions that are transfers",
    "init_to_cont_ratio_3y": "New petitions as a share of all its H-1B petitions",
    "naics2": "Industry",
    "lca_cases": "H-1B job filings (LCAs) last year",
    "lca_workers": "Positions on its H-1B job filings last year",
    "lca_new_hire_workers": "Positions filed for new hires or transfers last year",
    "lca_q4_cases": "H-1B job filings in the latest quarter (Jul–Sep)",
    "lca_median_wage": "Median wage on its H-1B job filings",
    "lca_distinct_soc": "Different occupations on its H-1B job filings",
    "lca_withdrawn_share": "Share of H-1B job filings it withdrew",
    "lca_certified_share": "Share of H-1B job filings certified",
    "lca_computer_share": "Share of H-1B job filings in computer jobs",
    "lca_worksite_states": "States where its H-1B jobs are located",
    "lca_level_1_2_share": "Share of H-1B job filings at entry-level wages",
    "perm_certified": "Green card sponsorship cases certified (PERM)",
    "perm_cases": "Green card sponsorship cases decided (PERM)",
    "lca_h1b_dependent": "Declared itself H-1B dependent (a large share of H-1B staff)",
}
# Trends are stored in log points; students only need the direction.
_TRENDS = {"init_change_1y", "init_trend_3y"}


def plain_factor(factor: dict) -> tuple[str, str]:
    """(label, value) for one forecast factor from ``AppStore.prediction``."""
    feature = factor.get("feature", "")
    text = factor.get("text", "")
    label, _, value = text.rpartition(": ")
    if not label:  # no "label: value" shape; show the model text as is
        return text, ""
    if feature in _TRENDS:
        number = re.search(r"[-+]?\d+(\.\d+)?", value)
        x = float(number.group()) if number else 0.0
        value = "rising" if x > 0.05 else "falling" if x < -0.05 else "about flat"
    return PLAIN_FACTORS.get(feature, label), value


GLOSSARY: dict[str, str] = {
    "H-1B": "A work visa for jobs that need a degree. The employer files for it, so a "
    "company has to choose to sponsor you.",
    "New hire or transfer": "An H-1B petition for someone joining the company: a new H-1B "
    "worker, or someone moving their H-1B from another employer. VisaLens calls these new "
    "H-1B workers.",
    "Extension": "An H-1B petition to keep or change the job of someone already at the "
    "company. It says the company keeps sponsoring, not that it hires.",
    "Petition approval": "USCIS approved the H-1B petition. Counts are workers on approved "
    "petitions, not people hired.",
    "H-1B job filing (LCA)": "A Labor Condition Application, the Department of Labor step "
    "before an H-1B petition. It lists the job title, field, wage and location. A certified "
    "LCA is not a hire or a visa approval.",
    "Green card sponsorship (PERM)": "The first step of most employer green cards. A "
    "certified PERM case is not a green card.",
    "F-1": "The student visa most international students hold.",
    "CPT": "Curricular Practical Training: work during your degree, such as an internship "
    "or co-op, approved by your school.",
    "OPT and STEM OPT": "Optional Practical Training: up to 12 months of work after your "
    "degree, plus 24 more months for STEM degrees. You hold it yourself; it is not "
    "employer sponsorship.",
    "Sponsorship forecast": "A machine learning (XGBoost) estimate of whether the company "
    "files for at least one new H-1B worker next year. It is about the company, not your "
    "chances of being hired.",
}
