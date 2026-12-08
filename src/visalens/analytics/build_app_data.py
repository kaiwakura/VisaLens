"""Pipeline step: build the compact DuckDB database the Streamlit app reads.

Raw government files are several GB; the app only needs pre-aggregated employer-level
tables, which keeps the deployed database small enough for free hosting and makes every
page load a handful of indexed lookups.

``python -m visalens.analytics.build_app_data``
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime

import joblib
import pandas as pd

from visalens.analytics.occupations import normalize_title
from visalens.config import get_paths, load_config, setup_logging
from visalens.data import soc
from visalens.data.employer_names import normalize_employer_name

log = logging.getLogger(__name__)

TOP_TITLES_PER_ENTITY_YEAR = 25
MIN_WORKERS_FOR_SEVP_MATCH = 25
DEGREE_LEVELS = ("Bachelor's", "Master's", "Doctorate")


def uscis_tables(hub: pd.DataFrame) -> dict[str, pd.DataFrame]:
    count_cols = [c for c in hub.columns if c.endswith(("_approval", "_denial"))]
    yearly = hub.groupby(["entity_id", "fiscal_year"], observed=True)[count_cols].sum()
    states = (
        hub.assign(workers=hub[count_cols].sum(axis=1))
        .groupby(["entity_id", "fiscal_year", "state"], observed=True)["workers"]
        .sum()
    )
    aliases = (
        hub.groupby(["entity_id", "employer_name"], observed=True)
        .size()
        .rename("rows")
        .reset_index()
    )
    return {
        "uscis_yearly": yearly.reset_index(),
        "uscis_states": states.reset_index(),
        "aliases": aliases[["entity_id", "employer_name"]],
    }


def entity_table(
    attrs: pd.DataFrame, hub_yearly: pd.DataFrame, sectors: pd.DataFrame, aliases: pd.DataFrame
) -> pd.DataFrame:
    totals = hub_yearly.groupby("entity_id").agg(
        initial_approvals_total=("initial_approval", "sum"),
        continuing_approvals_total=("continuing_approval", "sum"),
        first_year=("fiscal_year", "min"),
        last_year=("fiscal_year", "max"),
    )
    ents = attrs.merge(totals.reset_index(), on="entity_id", how="left")
    ents = ents.merge(sectors, on="naics2", how="left")
    alias_text = aliases.groupby("entity_id")["employer_name"].agg(
        lambda s: " | ".join(sorted(set(s))[:20])
    )
    ents["search_text"] = (
        ents["entity_id"]
        + " | "
        + ents["display_name"].fillna("")
        + " | "
        + ents["entity_id"].map(alias_text).fillna("")
    ).str.upper()
    ents["activity"] = ents["initial_approvals_total"].fillna(0) + ents[
        "continuing_approvals_total"
    ].fillna(0)
    return ents


SOC_2018_FIRST_YEAR = 2023  # first fiscal year DOL files use SOC 2018 codes throughout


def lca_tables(lca: pd.DataFrame) -> dict[str, pd.DataFrame]:
    h1b = lca.loc[lca["visa_class"] == "H-1B"].copy()
    status = h1b["case_status"].astype(str)
    h1b["certified"] = status.str.startswith("Certified")
    h1b["denied"] = status == "Denied"
    h1b["withdrawn"] = status == "Withdrawn"
    h1b["certified_withdrawn"] = status == "Certified-Withdrawn"
    # Float with NaN, so files without the worker-type breakdown (before FY2017) stay
    # missing instead of summing to zero.
    h1b["new_hire_workers"] = (
        h1b["workers_new_employment"]
        + h1b["workers_change_employer"]
        + h1b["workers_new_concurrent"]
    ).astype("float64")
    key = ["entity_id", "fiscal_year"]
    grouped = h1b.groupby(key, observed=True)
    yearly = grouped.agg(
        lca_cases=("case_number", "size"),
        lca_certified=("certified", "sum"),
        lca_denied=("denied", "sum"),
        lca_withdrawn=("withdrawn", "sum"),
        lca_certified_withdrawn=("certified_withdrawn", "sum"),
        lca_workers=("workers_total", "sum"),
    )
    yearly["lca_new_hire_workers"] = grouped["new_hire_workers"].sum(min_count=1)
    yearly = yearly.reset_index()
    cert = h1b.loc[h1b["certified"]]
    occ_groups = cert.groupby([*key, "soc_code"], observed=True)
    occ = occ_groups.agg(cases=("case_number", "size"), workers=("workers_total", "sum"))
    occ["new_hire_workers"] = occ_groups["new_hire_workers"].sum(min_count=1)
    wages = occ_groups["wage_annual"].quantile([0.25, 0.5, 0.75]).unstack()
    wages.columns = ["wage_p25", "wage_p50", "wage_p75"]
    occ = occ.join(wages).reset_index()
    titles = (
        cert.groupby([*key, "job_title", "soc_code"], observed=True)
        .agg(cases=("case_number", "size"), wage_p50=("wage_annual", "median"))
        .reset_index()
    )
    titles = (
        titles.sort_values("cases", ascending=False).groupby(key).head(TOP_TITLES_PER_ENTITY_YEAR)
    )
    states = (
        cert.groupby([*key, "worksite_state"], observed=True)
        .agg(cases=("case_number", "size"))
        .reset_index()
    )
    levels = (
        cert.groupby([*key, "soc_code", "pw_wage_level"], observed=True)
        .agg(cases=("case_number", "size"))
        .reset_index()
    )
    # Empirical title -> SOC mapping across all employers, used to standardize titles.
    # Employers often file one title under several codes, so keep each title's main codes.
    title_soc = (
        cert.assign(title_norm=cert["job_title"].map(normalize_title, na_action="ignore"))
        .groupby(["title_norm", "soc_code"], observed=True)
        .size()
        .rename("cases")
        .reset_index()
    )
    title_soc["share"] = title_soc["cases"] / title_soc.groupby("title_norm")["cases"].transform(
        "sum"
    )
    title_soc = title_soc.loc[(title_soc["cases"] >= 5) & (title_soc["share"] >= 0.1)]
    # Most common title per code, preferring FY2023+ filings (SOC 2018 era) so harmonized
    # codes show their current name rather than the old SOC 2010 one.
    titled = lca.dropna(subset=["soc_code"]).assign(
        soc_title=lambda d: d["soc_title"].astype(str).str.strip().str.title(),
        recent=lambda d: d["fiscal_year"] >= SOC_2018_FIRST_YEAR,
    )
    soc_titles = (
        titled.groupby(["soc_code", "soc_title"], observed=True)
        .agg(recent=("recent", "sum"), n=("recent", "size"))
        .reset_index()
        .sort_values(["soc_code", "recent", "n", "soc_title"], ascending=[True, False, False, True])
        .drop_duplicates("soc_code")[["soc_code", "soc_title"]]
    )
    return {
        "lca_yearly": yearly,
        "lca_occupations": occ,
        "lca_titles": titles,
        "lca_states": states,
        "lca_wage_levels": levels,
        "title_soc": title_soc,
        "lca_soc_titles": soc_titles,
    }


def perm_tables(perm: pd.DataFrame) -> dict[str, pd.DataFrame]:
    status = perm["case_status"].astype(str)
    p = perm.assign(
        certified=status.isin(["Certified", "Certified-Expired"]),
        denied=status == "Denied",
        withdrawn=status == "Withdrawn",
    )
    key = ["entity_id", "fiscal_year"]
    yearly = (
        p.groupby(key, observed=True)
        .agg(
            perm_cases=("case_number", "size"),
            perm_certified=("certified", "sum"),
            perm_denied=("denied", "sum"),
            perm_withdrawn=("withdrawn", "sum"),
        )
        .reset_index()
    )
    occ = (
        p.groupby([*key, "soc_code"], observed=True)
        .agg(
            cases=("case_number", "size"),
            certified=("certified", "sum"),
            wage_p50=("wage_annual", "median"),
        )
        .reset_index()
    )
    majors = (
        p.dropna(subset=["worker_major"])
        .groupby([*key, "worker_major"], observed=True)
        .size()
        .rename("cases")
        .reset_index()
    )
    employees = (
        p.dropna(subset=["employer_num_employees"])
        .sort_values("decision_date")
        .groupby("entity_id")
        .tail(1)[["entity_id", "employer_num_employees", "fiscal_year"]]
        .rename(columns={"fiscal_year": "employees_reported_fy"})
    )
    return {
        "perm_yearly": yearly,
        "perm_occupations": occ,
        "perm_majors": majors,
        "perm_employees": employees,
        "perm_f1": perm_f1_cases(p),
    }


def perm_f1_cases(perm: pd.DataFrame) -> pd.DataFrame:
    """PERM cases for degree holders who were on F-1 status, per employer.

    Evidence that an employer sponsored a green card for someone who was a student or on
    OPT at filing. Not a share of students hired: many graduates move to H-1B first.
    Only forms up to FY2024 record the worker's status.
    """
    on_f1 = perm["class_of_admission"].astype(str).str.strip().eq("F-1") & perm[
        "worker_education"
    ].astype(str).isin(DEGREE_LEVELS)
    return (
        perm.loc[on_f1]
        .groupby("entity_id", observed=True)["fiscal_year"]
        .agg(
            f1_perm_cases="size",
            f1_perm_first="min",
            f1_perm_last="max",
        )
        .reset_index()
    )


def sevp_entity_map(sevp_names: pd.Series, entities: pd.DataFrame) -> pd.DataFrame:
    """Link ICE brand-level employer names to VisaLens entities by name prefix.

    ICE reports names such as "Amazon" that cover several legal entities. A match is
    recorded for every entity whose key equals the ICE name or starts with it followed by
    a space, limited to entities with real H-1B activity so tiny homonyms are skipped.
    """
    eligible = entities.loc[entities["activity"] >= MIN_WORKERS_FOR_SEVP_MATCH, "entity_id"]
    keys = pd.Series(eligible.to_numpy())
    rows = []
    for name in sevp_names.drop_duplicates():
        norm = normalize_employer_name(name)
        if not norm:
            continue
        hits = keys[(keys == norm) | keys.str.startswith(norm + " ")]
        rows.extend(
            {
                "sevp_name": name,
                "entity_id": e,
                "match_method": "exact" if e == norm else "name_prefix",
            }
            for e in hits
        )
    return pd.DataFrame(rows, columns=["sevp_name", "entity_id", "match_method"])


def build() -> None:
    paths = get_paths()
    cfg = load_config()
    proc = paths.processed
    hub = pd.read_parquet(proc / "uscis_hub_entities.parquet")
    attrs = pd.read_parquet(proc / "entity_attributes.parquet")
    sectors = pd.read_parquet(paths.interim / "naics_sectors.parquet")
    tables = uscis_tables(hub)
    tables["entities"] = entity_table(attrs, tables["uscis_yearly"], sectors, tables["aliases"])
    del tables["aliases"]

    dol = {}
    for source in ("lca", "perm"):
        path = proc / f"{source}_entities.parquet"
        if path.exists():
            dol[source] = pd.read_parquet(path)
        else:
            log.warning("%s data missing; app will show it as unavailable", source.upper())
    soc_harmonized = soc.harmonize_frames(dol, paths.raw / "crosswalk" / soc.CROSSWALK_FILE)
    builders = {"lca": lca_tables, "perm": perm_tables}
    for source, frame in dol.items():
        tables.update(builders[source](frame))
    del dol

    for name in (
        "cip_soc",
        "stem_cip",
        "onet_titles",
        "sevp_top_opt",
        "sevp_top_cpt",
        "sevp_national",
    ):
        tables[name] = pd.read_parquet(proc / f"{name}.parquet")
    sevp_names = pd.concat(
        [tables["sevp_top_opt"]["sevp_name"], tables["sevp_top_cpt"]["sevp_name"]]
    )
    tables["sevp_entity_map"] = sevp_entity_map(sevp_names, tables["entities"])

    pred_path = proc / "predictions.parquet"
    if pred_path.exists():
        tables["predictions"] = pd.read_parquet(pred_path)
    metrics_path = paths.artifacts / "metrics.json"
    bundle_path = paths.artifacts / "model.joblib"
    meta = {
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "uscis_years": f"FY{hub['fiscal_year'].min()}-FY{hub['fiscal_year'].max()}",
        "data_as_of": cfg["data_as_of"],
        "soc_harmonized": soc_harmonized,
        "sources_available": [
            s
            for s in ("uscis", "lca", "perm")
            if s == "uscis" or (proc / f"{s}_entities.parquet").exists()
        ],
    }
    if metrics_path.exists():
        meta["model_metrics"] = json.loads(metrics_path.read_text())
    if bundle_path.exists():
        bundle = joblib.load(bundle_path)
        meta["model_name"] = bundle["name"]
        meta["model_threshold"] = bundle["threshold"]
    tables["meta"] = pd.DataFrame(
        {"key": list(meta), "value": [json.dumps(v, default=str) for v in meta.values()]}
    )

    # Parquet (zstd) is several times smaller than a DuckDB file for these tables and
    # keeps every file well under GitHub's 100 MB limit. Rows are sorted by entity_id so
    # DuckDB can skip row groups using parquet min/max statistics.
    out_dir = paths.app_data
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.parquet"):
        old.unlink()
    total = 0
    for name, df in tables.items():
        if "entity_id" in df.columns:
            df = df.sort_values("entity_id", kind="stable")
        path = out_dir / f"{name}.parquet"
        df.to_parquet(path, index=False, compression="zstd", row_group_size=50_000)
        total += path.stat().st_size
        log.info("%-18s %9d rows %7.1f MB", name, len(df), path.stat().st_size / 1e6)
    log.info("Wrote %d tables to %s (%.1f MB)", len(tables), out_dir, total / 1e6)


if __name__ == "__main__":
    setup_logging()
    build()
