"""Company-level statistics shown on the dashboard.

Definitions used throughout VisaLens (kept deliberately separate):

* Sponsorship volume: number of initial-employment H-1B workers USCIS approved.
* Sponsorship intensity: volume relative to company size. Requires an employee count;
  the only public one is the self-reported payroll size on PERM forms, so intensity is a
  labelled proxy when available and "unavailable" otherwise.
* Petition approval rate: approvals / (approvals + denials) on USCIS *first decisions*,
  reported separately for initial and continuing employment.
* Share of new hires sponsored: requires total new hires per employer, which no public
  dataset provides. VisaLens always reports it as unavailable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

MIN_DECISIONS_FOR_RATE = 10


def wilson_interval(successes: float, n: float, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval; better behaved than the normal approximation near 0/1."""
    if n <= 0:
        return (math.nan, math.nan)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def approval_rate(approvals: float, denials: float) -> float:
    total = approvals + denials
    return approvals / total if total > 0 else math.nan


def uscis_yearly(rows: pd.DataFrame, years: range | None = None) -> pd.DataFrame:
    """Per-fiscal-year USCIS counts and rates for one entity (zeros for missing years)."""
    count_cols = [c for c in rows.columns if c.endswith(("_approval", "_denial"))]
    yearly = rows.groupby("fiscal_year")[count_cols].sum()
    if years is not None:
        yearly = yearly.reindex(list(years), fill_value=0)
    yearly = yearly.sort_index()
    for family in ("initial", "continuing"):
        app, den = yearly[f"{family}_approval"], yearly[f"{family}_denial"]
        yearly[f"{family}_decisions"] = app + den
        yearly[f"{family}_approval_rate"] = (app / (app + den)).where(app + den > 0)
    prev = yearly["initial_approval"].shift(1)
    yearly["initial_approval_yoy"] = ((yearly["initial_approval"] - prev) / prev).where(prev > 0)
    return yearly.reset_index()


@dataclass
class Metric:
    name: str
    value: float | None
    display: str
    definition: str
    available: bool
    note: str = ""


def sponsorship_metrics(
    yearly: pd.DataFrame, latest_years: int = 3, employee_count: float | None = None
) -> list[Metric]:
    """The four sponsorship metrics, each with its own definition and availability."""
    recent = yearly.tail(latest_years)
    span = f"FY{int(recent['fiscal_year'].min())}-{int(recent['fiscal_year'].max())}"
    volume = float(recent["initial_approval"].sum())
    app, den = float(recent["initial_approval"].sum()), float(recent["initial_denial"].sum())
    rate = approval_rate(app, den)
    low, high = wilson_interval(app, app + den)
    small = (app + den) < MIN_DECISIONS_FOR_RATE
    metrics = [
        Metric(
            "Sponsorship volume",
            volume,
            f"{volume:,.0f} workers",
            f"Initial-employment H-1B workers approved by USCIS, {span}.",
            True,
        ),
        Metric(
            "Initial petition approval rate",
            None if math.isnan(rate) else rate,
            "n/a" if math.isnan(rate) else f"{rate:.1%}",
            f"Approvals / (approvals + denials) on USCIS first decisions for initial "
            f"employment, {span}.",
            not math.isnan(rate),
            note=(
                ""
                if math.isnan(rate)
                else f"95% interval {low:.1%}-{high:.1%} from {app + den:,.0f} decisions"
                + ("; small sample" if small else "")
            ),
        ),
    ]
    if employee_count and employee_count > 0:
        per_k = volume / latest_years / employee_count * 1000
        metrics.append(
            Metric(
                "Sponsorship intensity (proxy)",
                per_k,
                f"{per_k:,.1f} per 1,000 employees/yr",
                "Average yearly initial H-1B approvals per 1,000 employees, using the employee "
                "count the employer self-reported on its most recent PERM form.",
                True,
                note="Proxy only: employee counts are self-reported and may cover a different "
                "legal entity or date.",
            )
        )
    else:
        metrics.append(
            Metric(
                "Sponsorship intensity",
                None,
                "Unavailable",
                "Needs a reliable employee count for this employer.",
                False,
                note="No employee count is available in the integrated public data.",
            )
        )
    metrics.append(
        Metric(
            "Share of new hires sponsored",
            None,
            "Unavailable",
            "Percentage of all new hires who received visa sponsorship.",
            False,
            note="No public dataset reports an employer's total new hires, so this cannot be "
            "calculated. Filing volume is not a substitute for it.",
        )
    )
    return metrics


def distribution(df: pd.DataFrame, by: str, weight: str, top: int = 10) -> pd.DataFrame:
    """Top categories by weight with their share of the total."""
    totals = df.groupby(by, observed=True)[weight].sum().sort_values(ascending=False)
    share = totals / totals.sum() if totals.sum() > 0 else totals * np.nan
    out = pd.DataFrame({by: totals.index, weight: totals.to_numpy(), "share": share.to_numpy()})
    return out.head(top).reset_index(drop=True)
