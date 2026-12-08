"""Build the employer-by-origin-year modelling table.

Prediction task
---------------
For an employer that had at least one *initial-employment* H-1B worker decision (approval
or denial) in fiscal years t-2..t, predict whether it will have at least one such decision
in fiscal year t+1.

* Initial employment = new employment + new concurrent + change of employer (workers
  joining this employer), as published by the USCIS H-1B Employer Data Hub.
* Absence from the hub in a year is treated as a confirmed zero, because the hub lists
  every petitioner with a first decision that year. The caveat (a renamed employer looks
  like a zero) is documented in docs/methodology.md.
* All features for origin t use only data from fiscal years <= t.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from visalens.config import get_paths, load_config, setup_logging
from visalens.data import soc

log = logging.getLogger(__name__)

INITIAL_COLS = ["initial_approval", "initial_denial"]
COUNT_COLS = [
    "new_employment_approval",
    "new_employment_denial",
    "new_concurrent_approval",
    "new_concurrent_denial",
    "change_of_employer_approval",
    "change_of_employer_denial",
    "continuation_approval",
    "continuation_denial",
    "change_same_employer_approval",
    "change_same_employer_denial",
    "amended_approval",
    "amended_denial",
    "initial_approval",
    "initial_denial",
    "continuing_approval",
    "continuing_denial",
]
# Computer occupations: 15-11xx in SOC 2010 (DOL files to ~FY2022), 15-12xx in SOC 2018.
COMPUTER_SOC_PREFIXES = ("15-11", "15-12")


def uscis_panel(hub: pd.DataFrame, entity_col: str = "entity_id") -> pd.DataFrame:
    """Dense entity x fiscal-year panel; missing years are zeros."""
    yearly = hub.groupby([entity_col, "fiscal_year"], observed=True)[COUNT_COLS].sum()
    years = range(int(hub["fiscal_year"].min()), int(hub["fiscal_year"].max()) + 1)
    full_index = pd.MultiIndex.from_product(
        [yearly.index.get_level_values(0).unique(), years], names=[entity_col, "fiscal_year"]
    )
    panel = yearly.reindex(full_index, fill_value=0).reset_index()
    panel["initial_total"] = panel["initial_approval"] + panel["initial_denial"]
    panel["continuing_total"] = panel["continuing_approval"] + panel["continuing_denial"]
    return panel


def _lagged(panel: pd.DataFrame, col: str, lag: int, entity_col: str) -> pd.Series:
    return panel.groupby(entity_col, observed=True)[col].shift(lag)


def _rate(num: pd.Series, den: pd.Series) -> pd.Series:
    return (num / den).where(den > 0)


def uscis_features(
    panel: pd.DataFrame, entity_col: str = "entity_id", first_year: int | None = None
) -> pd.DataFrame:
    """History features computed at every (entity, fiscal_year = origin t).

    The panel is dense (one row per entity per year), so lags and rolling windows are
    plain group-wise shifts.
    """
    p = panel.sort_values([entity_col, "fiscal_year"]).reset_index(drop=True)
    g = p.groupby(entity_col, observed=True, sort=False)
    first_year = first_year or int(p["fiscal_year"].min())

    def lag(col: str, k: int) -> pd.Series:
        return g[col].shift(k)

    def roll3(col: str) -> pd.Series:
        return p[col] + lag(col, 1).fillna(0) + lag(col, 2).fillna(0)

    feats = pd.DataFrame({entity_col: p[entity_col], "origin_year": p["fiscal_year"]})
    init = p["initial_total"]
    feats["init_t"] = init
    feats["init_t1"] = lag("initial_total", 1)
    feats["init_t2"] = lag("initial_total", 2)
    feats["init_mean_3y"] = feats[["init_t", "init_t1", "init_t2"]].mean(axis=1)
    feats["init_change_1y"] = np.log1p(feats["init_t"]) - np.log1p(feats["init_t1"])
    # Least-squares slope of log1p(initial) over t-2..t with x = -1, 0, 1.
    feats["init_trend_3y"] = (np.log1p(feats["init_t"]) - np.log1p(feats["init_t2"])) / 2
    feats["init_active_years_3y"] = (feats[["init_t", "init_t1", "init_t2"]] > 0).sum(axis=1)

    active = (init > 0).astype("int16")
    feats["init_active_years_all"] = active.groupby(p[entity_col], sort=False).cumsum()
    feats["init_active_share_all"] = feats["init_active_years_all"] / (
        p["fiscal_year"] - first_year + 1
    )
    # Consecutive active years ending at t: reset the running count at every inactive year.
    resets = (active == 0).astype(int).groupby(p[entity_col], sort=False).cumsum()
    feats["init_streak"] = active.groupby([p[entity_col], resets], sort=False).cumsum()

    any_activity = (p["initial_total"] + p["continuing_total"]) > 0
    # First active year, visible only once it has happened (no peeking at later years).
    first_seen = (
        p["fiscal_year"].where(any_activity).groupby(p[entity_col], sort=False).transform("min")
    )
    first_seen = first_seen.where(first_seen <= p["fiscal_year"])
    feats["years_since_first_seen"] = p["fiscal_year"] - first_seen
    last_init = p["fiscal_year"].where(init > 0).groupby(p[entity_col], sort=False).ffill()
    feats["years_since_last_initial"] = p["fiscal_year"] - last_init

    app3, den3 = roll3("initial_approval"), roll3("initial_denial")
    init3 = app3 + den3
    feats["init_denial_rate_3y"] = _rate(den3, init3)
    capp3, cden3 = roll3("continuing_approval"), roll3("continuing_denial")
    feats["cont_denial_rate_3y"] = _rate(cden3, capp3 + cden3)
    feats["cont_t"] = p["continuing_total"]
    feats["cont_mean_3y"] = roll3("continuing_total") / 3
    feats["new_employment_share_3y"] = _rate(
        roll3("new_employment_approval") + roll3("new_employment_denial"), init3
    )
    feats["change_employer_share_3y"] = _rate(
        roll3("change_of_employer_approval") + roll3("change_of_employer_denial"), init3
    )
    feats["init_to_cont_ratio_3y"] = _rate(init3, init3 + capp3 + cden3)

    # Label: any initial-employment decision in t+1; missing for the last observed year.
    next_init = g["initial_total"].shift(-1)
    feats["label"] = next_init.gt(0).astype("Int8").where(next_init.notna())
    feats["next_initial_total"] = next_init
    return feats


def industry_as_of(hub: pd.DataFrame, entity_col: str = "entity_id") -> pd.DataFrame:
    """Most recent known 2-digit NAICS sector for each entity at each origin year.

    Using a single all-years value would leak future filings into earlier rows, so the
    sector is carried forward from the latest year <= t that reported one.
    """
    weight = hub["initial_approval"] + hub["continuing_approval"] + 1
    yearly = (
        hub.assign(weight=weight)
        .dropna(subset=["naics2"])
        .groupby([entity_col, "fiscal_year", "naics2"], observed=True)["weight"]
        .sum()
        .reset_index()
        .sort_values("weight")
        .drop_duplicates([entity_col, "fiscal_year"], keep="last")
    )
    years = range(int(hub["fiscal_year"].min()), int(hub["fiscal_year"].max()) + 1)
    grid = pd.MultiIndex.from_product(
        [yearly[entity_col].unique(), years], names=[entity_col, "fiscal_year"]
    )
    filled = (
        yearly.set_index([entity_col, "fiscal_year"])["naics2"]
        .reindex(grid)
        .groupby(level=0)
        .ffill()
        .reset_index()
    )
    return filled.rename(columns={"fiscal_year": "origin_year"})


def lca_features(lca: pd.DataFrame, entity_col: str = "entity_id") -> pd.DataFrame:
    """Per entity and fiscal year aggregates from H-1B LCAs decided in that year."""
    h1b = lca.loc[lca["visa_class"] == "H-1B"].copy()
    h1b["certified"] = h1b["case_status"].astype(str).str.startswith("Certified")
    # Includes "Certified-Withdrawn": the employer certified a position, then dropped it.
    h1b["withdrawn"] = h1b["case_status"].astype(str).str.contains("Withdrawn")
    h1b["computer"] = h1b["soc_code"].astype(str).str.startswith(COMPUTER_SOC_PREFIXES)
    h1b["level_1_2"] = h1b["pw_wage_level"].astype(str).isin(["I", "II"])
    h1b["q4"] = h1b["decision_date"].dt.month.isin([7, 8, 9])
    # Worker-type columns start in FY2017; earlier rows are missing, not zero.
    h1b["new_hire_workers"] = (
        h1b["workers_new_employment"].astype("Float64")
        + h1b["workers_change_employer"].astype("Float64")
        + h1b["workers_new_concurrent"].astype("Float64")
    )
    h1b["workers_total"] = h1b["workers_total"].astype("Float64")
    grouped = h1b.groupby([entity_col, "fiscal_year"], observed=True)
    out = grouped.agg(
        lca_cases=("case_number", "size"),
        lca_certified_share=("certified", "mean"),
        lca_withdrawn_share=("withdrawn", "mean"),
        lca_workers=("workers_total", "sum"),
        lca_new_hire_workers=("new_hire_workers", "sum"),
        lca_q4_cases=("q4", "sum"),
        lca_distinct_soc=("soc_code", "nunique"),
        lca_computer_share=("computer", "mean"),
        lca_level_1_2_share=("level_1_2", "mean"),
        lca_median_wage=("wage_annual", "median"),
        lca_worksite_states=("worksite_state", "nunique"),
        lca_h1b_dependent=("h1b_dependent", "max"),
        new_hire_known=("new_hire_workers", "count"),
    ).reset_index()
    out["lca_new_hire_workers"] = (
        out["lca_new_hire_workers"].astype(float).where(out.pop("new_hire_known") > 0)
    )
    out["lca_workers"] = out["lca_workers"].astype(float)
    out["lca_h1b_dependent"] = out["lca_h1b_dependent"].astype(float)
    return out.rename(columns={"fiscal_year": "origin_year"})


def perm_features(perm: pd.DataFrame, entity_col: str = "entity_id") -> pd.DataFrame:
    perm = perm.copy()
    perm["certified"] = perm["case_status"].astype(str).str.startswith("Certified")
    out = (
        perm.groupby([entity_col, "fiscal_year"], observed=True)
        .agg(
            perm_cases=("case_number", "size"),
            perm_certified=("certified", "sum"),
        )
        .reset_index()
    )
    return out.rename(columns={"fiscal_year": "origin_year"})


def build_modelling_table(
    hub: pd.DataFrame,
    lca: pd.DataFrame | None,
    perm: pd.DataFrame | None,
    first_origin: int | None = None,
) -> pd.DataFrame:
    """Join USCIS history, LCA and PERM features; keep employers active in t-2..t."""
    feats = uscis_features(uscis_panel(hub))
    table = feats.loc[feats["init_active_years_3y"] > 0]
    if first_origin is not None:
        table = table.loc[table["origin_year"] >= first_origin]

    if lca is not None:
        table = table.merge(lca_features(lca), on=["entity_id", "origin_year"], how="left")
        lca_cols = [c for c in table.columns if c.startswith("lca_")]
        # No LCA in a year the files cover means zero filings. Years the files do not cover
        # (and pre-FY2017 worker-type counts, which DOL did not publish) stay missing.
        covered = table["origin_year"].isin(lca["fiscal_year"].unique())
        with_breakdown = table["origin_year"].isin(
            lca.loc[lca["workers_new_employment"].notna(), "fiscal_year"].unique()
        )
        for col in ["lca_cases", "lca_workers", "lca_q4_cases"]:
            table.loc[covered, col] = table.loc[covered, col].fillna(0)
        table.loc[with_breakdown, "lca_new_hire_workers"] = table.loc[
            with_breakdown, "lca_new_hire_workers"
        ].fillna(0)
        # Share/median features stay NaN when there were no LCAs: "undefined", not zero.
        log.info(
            "LCA features: %d columns, %.1f%% of rows with any LCA",
            len(lca_cols),
            100 * (table["lca_cases"] > 0).mean(),
        )
    if perm is not None:
        table = table.merge(perm_features(perm), on=["entity_id", "origin_year"], how="left")
        covered = table["origin_year"].isin(perm["fiscal_year"].unique())
        for col in ["perm_cases", "perm_certified"]:
            table.loc[covered, col] = table.loc[covered, col].fillna(0)
    table = table.merge(industry_as_of(hub), on=["entity_id", "origin_year"], how="left")
    return table.reset_index(drop=True)


def main() -> None:
    cfg = load_config()
    paths = get_paths()
    hub = pd.read_parquet(paths.processed / "uscis_hub_entities.parquet")
    optional = {}
    for source in ("lca", "perm"):
        path = paths.processed / f"{source}_entities.parquet"
        optional[source] = pd.read_parquet(path) if path.exists() else None
        if optional[source] is None:
            log.warning("%s not available; its features are omitted", source.upper())
    # Same SOC 2018 codes as the app, so occupation counts mean the same thing every year.
    soc.harmonize_frames(
        {k: v for k, v in optional.items() if v is not None},
        paths.raw / "crosswalk" / soc.CROSSWALK_FILE,
    )
    table = build_modelling_table(
        hub,
        optional["lca"],
        optional["perm"],
        first_origin=cfg["model"]["first_origin"],
    )
    table.to_parquet(paths.processed / "modelling_table.parquet", index=False)
    log.info(
        "Modelling table: %d rows, %d labelled, origins %d-%d",
        len(table),
        table["label"].notna().sum(),
        table["origin_year"].min(),
        table["origin_year"].max(),
    )


if __name__ == "__main__":
    setup_logging()
    main()
