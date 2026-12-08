"""Pipeline step 1: raw files -> cleaned, entity-resolved parquet tables.

``python -m visalens.data.build [--force]``
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from visalens.config import get_paths, load_config, setup_logging
from visalens.data import ingest_lca, ingest_perm, ingest_reference, ingest_uscis
from visalens.data.employer_names import display_name, normalize_series
from visalens.data.entity_matching import (
    MatchConfig,
    cluster_uscis_names,
    dol_reference,
    match_employers,
    uscis_reference,
)

log = logging.getLogger(__name__)


def _load_or_build(name: str, builder, force: bool) -> pd.DataFrame:
    path = get_paths().interim / f"{name}.parquet"
    if path.exists() and not force:
        log.info("Using cached %s", path.name)
        df = pd.read_parquet(path)
        # Re-key cached rows so changes to name normalization apply without re-reading files.
        df["employer_key"] = normalize_series(df["employer_name"])
        return df.loc[df["employer_key"] != ""].reset_index(drop=True)
    return builder()


def entity_attributes(
    hub: pd.DataFrame, lca: pd.DataFrame | None, perm: pd.DataFrame | None
) -> pd.DataFrame:
    """Display name, industry and coverage flags for every entity."""
    rows = hub.assign(weight=hub["initial_approval"] + hub["continuing_approval"] + 1)
    # Most recent spelling with the most workers is the display name.
    latest = rows.sort_values(["fiscal_year", "weight"]).groupby("entity_id").tail(1)
    attrs = latest[["entity_id", "employer_name", "state", "city"]].rename(
        columns={"employer_name": "display_name", "state": "hq_state", "city": "hq_city"}
    )
    naics = (
        rows.dropna(subset=["naics2"])
        .groupby(["entity_id", "naics2"])["weight"]
        .sum()
        .reset_index()
        .sort_values("weight")
        .groupby("entity_id")
        .tail(1)
    )
    attrs = attrs.merge(naics[["entity_id", "naics2"]], on="entity_id", how="left")
    attrs["has_uscis"] = True

    dol_only = []
    for source, df in (("lca", lca), ("perm", perm)):
        if df is None:
            continue
        extra = df.loc[~df["entity_id"].isin(attrs["entity_id"])]
        if extra.empty:
            continue
        names = extra.groupby("entity_id")["employer_name"].agg(display_name).rename("display_name")
        state = (
            extra.groupby("entity_id")["employer_state"]
            .agg(lambda s: s.mode().iloc[0] if s.notna().any() else pd.NA)
            .rename("hq_state")
        )
        dol_only.append(pd.concat([names, state], axis=1).reset_index().assign(source=source))
    if dol_only:
        extra = pd.concat(dol_only).drop_duplicates("entity_id")
        extra["has_uscis"] = False
        attrs = pd.concat([attrs, extra.drop(columns="source")], ignore_index=True)
    attrs["has_lca"] = attrs["entity_id"].isin(lca["entity_id"]) if lca is not None else False
    attrs["has_perm"] = attrs["entity_id"].isin(perm["entity_id"]) if perm is not None else False
    return attrs


def _raw_available(subdir: str, pattern: str) -> bool:
    return any((get_paths().raw / subdir).glob(pattern))


def main(force: bool = False) -> None:
    cfg = load_config()
    paths = get_paths()
    paths.processed.mkdir(parents=True, exist_ok=True)
    hub = _load_or_build("uscis_hub", ingest_uscis.build, force)
    ingest_reference.build()

    clusters = cluster_uscis_names(hub)
    hub = hub.merge(clusters, on="employer_key", how="left", validate="many_to_one")
    hub.to_parquet(paths.processed / "uscis_hub_entities.parquet", index=False)

    # DOL sources are optional so the USCIS-only pipeline can run while they are missing.
    dol: dict[str, pd.DataFrame | None] = {"lca": None, "perm": None}
    builders = {
        "lca": (ingest_lca.build, "lca", "*FY*"),
        "perm": (ingest_perm.build, "perm", "*FY*"),
    }
    match_cfg = MatchConfig(
        cfg["entity_matching"]["fuzzy_threshold"], cfg["entity_matching"]["require_same_state"]
    )
    uscis_ref = uscis_reference(hub)
    crosswalks = []
    for source, (builder, subdir, pattern) in builders.items():
        cached = (paths.interim / f"{source}.parquet").exists()
        if not cached and not _raw_available(subdir, pattern):
            log.warning("No %s files found; continuing without them", source.upper())
            continue
        df = _load_or_build(source, builder, force)
        xwalk = match_employers(dol_reference(df), uscis_ref, match_cfg).assign(source=source)
        crosswalks.append(xwalk)
        mapped = df.merge(
            xwalk[["employer_key", "entity_id", "match_type"]],
            on="employer_key",
            how="left",
            validate="many_to_one",
        )
        mapped.to_parquet(paths.processed / f"{source}_entities.parquet", index=False)
        dol[source] = mapped
    if crosswalks:
        pd.concat(crosswalks).to_parquet(paths.processed / "entity_crosswalk.parquet", index=False)
    attrs = entity_attributes(hub, dol["lca"], dol["perm"])
    attrs.to_parquet(paths.processed / "entity_attributes.parquet", index=False)
    log.info("Entities: %d (%d with USCIS data)", len(attrs), attrs["has_uscis"].sum())


if __name__ == "__main__":
    setup_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="re-read raw files")
    main(parser.parse_args().force)
