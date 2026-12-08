"""Model explanations: SHAP values for tree models, exact linear attributions otherwise.

Attributions are computed on the model's log-odds output before isotonic calibration.
Calibration is monotone, so the *direction* and ranking of each factor carry over to the
displayed probability, but the per-factor magnitudes are in log-odds units.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

# Plain-language templates. {v} is the employer's value for that feature at origin t.
FEATURE_TEXT: dict[str, tuple[str, str]] = {
    # feature: (label, value format)
    "init_t": ("Initial-employment H-1B workers decided in the latest year", "{v:,.0f}"),
    "init_t1": ("Initial-employment workers one year earlier", "{v:,.0f}"),
    "init_t2": ("Initial-employment workers two years earlier", "{v:,.0f}"),
    "init_mean_3y": ("Average initial-employment workers per year (3 yrs)", "{v:,.1f}"),
    "init_change_1y": ("Change in initial-employment volume vs. prior year", "{v:+.2f} log pts"),
    "init_trend_3y": ("3-year trend in initial-employment volume", "{v:+.2f} log pts/yr"),
    "init_active_years_3y": ("Years with initial filings in the last 3", "{v:.0f} of 3"),
    "init_active_years_all": ("Years with initial filings since FY2014", "{v:.0f}"),
    "init_active_share_all": ("Share of observed years with initial filings", "{v:.0%}"),
    "init_streak": ("Consecutive years with initial filings", "{v:.0f}"),
    "years_since_first_seen": ("Years since first H-1B activity in the data", "{v:.0f}"),
    "years_since_last_initial": ("Years since the last initial filing", "{v:.0f}"),
    "init_denial_rate_3y": ("Initial-employment denial rate (3 yrs)", "{v:.1%}"),
    "cont_denial_rate_3y": ("Continuing-employment denial rate (3 yrs)", "{v:.1%}"),
    "cont_t": ("Continuing-employment workers in the latest year", "{v:,.0f}"),
    "cont_mean_3y": ("Average continuing-employment workers per year", "{v:,.1f}"),
    "new_employment_share_3y": ("Share of initial filings that are new employment", "{v:.0%}"),
    "change_employer_share_3y": ("Share of initial filings that are transfers", "{v:.0%}"),
    "init_to_cont_ratio_3y": ("Initial filings as a share of all filings", "{v:.0%}"),
    "naics2": ("Industry sector (NAICS)", "{v}"),
    "lca_cases": ("H-1B LCAs decided in the latest year", "{v:,.0f}"),
    "lca_workers": ("Worker positions on those LCAs", "{v:,.0f}"),
    "lca_new_hire_workers": ("LCA positions for new hires or transfers", "{v:,.0f}"),
    "lca_q4_cases": ("LCAs decided in the latest quarter (Jul-Sep)", "{v:,.0f}"),
    "lca_distinct_soc": ("Distinct occupations on LCAs", "{v:,.0f}"),
    "lca_certified_share": ("Share of LCAs certified", "{v:.0%}"),
    "lca_withdrawn_share": ("Share of LCAs withdrawn", "{v:.0%}"),
    "lca_computer_share": ("Share of LCAs in computer occupations", "{v:.0%}"),
    "lca_level_1_2_share": ("Share of LCAs at entry wage levels I-II", "{v:.0%}"),
    "lca_median_wage": ("Median LCA wage", "${v:,.0f}"),
    "lca_worksite_states": ("States with LCA worksites", "{v:,.0f}"),
    "lca_h1b_dependent": ("Declared H-1B dependent employer", "{v:yes/no}"),
    "perm_cases": ("PERM labor certification cases decided", "{v:,.0f}"),
    "perm_certified": ("PERM cases certified", "{v:,.0f}"),
}


def base_feature(transformed_name: str, features: list[str]) -> str:
    """Map a ColumnTransformer output name back to the raw feature it came from."""
    name = transformed_name.split("__", 1)[-1]
    name = name.removeprefix("missingindicator_")
    for feature in sorted(features, key=len, reverse=True):
        if name == feature or name.startswith(feature + "_"):
            return feature
    return name


def attributions(pipeline: Pipeline, X: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Per-row contribution of every raw feature to the log-odds, summed over its columns."""
    prep, model = pipeline.named_steps["prep"], pipeline.named_steps["model"]
    Xt = prep.transform(X)
    names = prep.get_feature_names_out()
    if hasattr(model, "coef_"):
        # For a linear model coef * (x - mean) is the exact SHAP value (independent features).
        values = (np.asarray(Xt) - np.asarray(Xt).mean(axis=0)) * model.coef_[0]
    else:
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(Xt)
        if isinstance(values, list):
            values = values[1]
        values = np.asarray(values)
        if values.ndim == 3:
            values = values[:, :, 1]
    frame = pd.DataFrame(values, columns=names, index=X.index)
    mapping = {n: base_feature(n, features) for n in names}
    return frame.T.groupby(mapping).sum().T.reindex(columns=features, fill_value=0.0)


def describe_value(feature: str, value: object) -> str:
    label, fmt = FEATURE_TEXT.get(feature, (feature, "{v}"))
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return f"{label}: not available"
    if fmt == "{v:yes/no}":
        return f"{label}: {'yes' if float(value) >= 0.5 else 'no'}"
    try:
        return f"{label}: {fmt.format(v=value)}"
    except (ValueError, TypeError):
        return f"{label}: {value}"


def top_factors(contrib: pd.Series, values: pd.Series, k: int = 4) -> list[dict[str, object]]:
    """The k largest absolute contributions for one employer, with readable text."""
    order = contrib.abs().sort_values(ascending=False).index[:k]
    return [
        {
            "feature": f,
            "contribution": float(contrib[f]),
            "direction": "raises" if contrib[f] > 0 else "lowers",
            "text": describe_value(f, values.get(f)),
        }
        for f in order
        if contrib[f] != 0
    ]


def global_importance(contrib: pd.DataFrame) -> pd.Series:
    """Mean |attribution| per feature: the standard SHAP global importance."""
    return contrib.abs().mean().sort_values(ascending=False)
