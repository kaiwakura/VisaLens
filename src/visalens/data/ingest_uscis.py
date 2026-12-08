"""Ingest the USCIS H-1B Employer Data Hub export.

The Tableau crosstab export is long format: one row per (employer-location row, measure).
We pivot it to one row per employer-location-year with twelve count columns, validate it,
and write a single parquet file.

Counts are numbers of *workers* (beneficiaries) on petitions receiving a first decision
in the fiscal year, not numbers of petitions.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from visalens.config import get_paths, load_config, setup_logging
from visalens.data.employer_names import normalize_series
from visalens.data.schemas import USCIS_CATEGORIES, validate_columns

log = logging.getLogger(__name__)

_RAW_COLUMNS = {
    "Employer (Petitioner) Name": "employer_name",
    "Fiscal Year": "fiscal_year",
    "Industry (NAICS) Code": "naics_raw",
    "Measure Names": "measure",
    "Petitioner City": "city",
    "Petitioner State": "state",
    "Petitioner Zip Code": "zip",
    "Tax ID": "tax_id",
    "Line by line": "line_id",
    "Measure Values": "value",
}

_MEASURES = {
    f"{label} {outcome.title()}": f"{key}_{outcome}"
    for key, label in USCIS_CATEGORIES.items()
    for outcome in ("approval", "denial")
}


def read_hub_file(path: Path) -> pd.DataFrame:
    """Read one fiscal-year export and pivot it to wide format."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.columns = [c.strip() for c in df.columns]
    validate_columns(df, _RAW_COLUMNS, source=path.name)
    df = df.rename(columns=_RAW_COLUMNS)

    unknown = set(df["measure"].unique()) - set(_MEASURES)
    if unknown:
        raise ValueError(f"{path.name}: unexpected measures {sorted(unknown)}")

    df["value"] = pd.to_numeric(df["value"].str.replace(",", ""), errors="coerce").fillna(0)
    id_cols = [
        "fiscal_year",
        "line_id",
        "employer_name",
        "naics_raw",
        "city",
        "state",
        "zip",
        "tax_id",
    ]
    wide = (
        df.pivot_table(
            index=id_cols, columns="measure", values="value", aggfunc="sum", fill_value=0
        )
        .rename(columns=_MEASURES)
        .reset_index()
    )
    wide.columns.name = None
    for col in _MEASURES.values():
        if col not in wide:
            wide[col] = 0
    return wide


def clean_hub(df: pd.DataFrame) -> pd.DataFrame:
    """Type conversion, name normalization and derived initial/continuing totals."""
    out = df.copy()
    out["fiscal_year"] = out["fiscal_year"].astype("int16")
    count_cols = list(_MEASURES.values())
    out[count_cols] = out[count_cols].astype("int32")
    # NAICS is published at the 2-digit level; 99 (or blank) means unknown.
    naics = out["naics_raw"].str.extract(r"^(\d{2})")[0]
    out["naics2"] = naics.where(naics.notna() & (naics != "99")).astype("string")
    out["employer_key"] = normalize_series(out["employer_name"])
    for col in ["employer_name", "city", "state", "zip", "tax_id"]:
        out[col] = out[col].str.strip().replace("", pd.NA).astype("string")

    # VisaLens groups the six I-129 basis-for-classification categories into the two
    # families USCIS historically published: "initial" (a worker starting with this
    # employer) and "continuing" (an existing worker staying with it).
    initial = ["new_employment", "new_concurrent", "change_of_employer"]
    continuing = ["continuation", "change_same_employer", "amended"]
    for family, cats in (("initial", initial), ("continuing", continuing)):
        for outcome in ("approval", "denial"):
            out[f"{family}_{outcome}"] = out[[f"{c}_{outcome}" for c in cats]].sum(axis=1)

    blank = out["employer_key"] == ""
    if blank.any():
        log.info(
            "Dropping %d rows with no employer name (%d workers)",
            blank.sum(),
            out.loc[blank, ["initial_approval", "continuing_approval"]].sum().sum(),
        )
    out = out.loc[~blank]
    total = out[count_cols].sum(axis=1)
    return out.loc[total > 0].drop(columns=["naics_raw", "line_id"]).reset_index(drop=True)


def naics_sectors(raw: pd.DataFrame) -> pd.DataFrame:
    """Sector labels exactly as USCIS publishes them, e.g. '54 - Professional, ...'."""
    parts = (
        raw["naics_raw"]
        .drop_duplicates()
        .str.extract(r"^(\d{2})(?:\s*-\s*\d{2})*\s*-\s*(.+)$")
        .dropna()
    )
    parts.columns = ["naics2", "sector"]
    return parts.drop_duplicates("naics2").sort_values("naics2").reset_index(drop=True)


def build(raw_dir: Path | None = None, out_dir: Path | None = None) -> pd.DataFrame:
    paths = get_paths()
    raw_dir = raw_dir or paths.raw / "uscis_hub"
    out_dir = out_dir or paths.interim
    first, last = load_config()["years"]["uscis"]
    frames = []
    for fy in range(first, last + 1):
        path = raw_dir / f"h1b_hub_fy{fy}.csv"
        if not path.exists():
            log.warning("Missing %s", path)
            continue
        wide = read_hub_file(path)
        years = wide["fiscal_year"].unique()
        if list(years) != [str(fy)]:
            raise ValueError(f"{path.name} contains fiscal years {years}, expected {fy}")
        frames.append(wide)
        log.info("FY%d: %d employer-location rows", fy, len(wide))
    raw = pd.concat(frames, ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    naics_sectors(raw).to_parquet(out_dir / "naics_sectors.parquet", index=False)
    hub = clean_hub(raw)
    hub.to_parquet(out_dir / "uscis_hub.parquet", index=False)
    log.info("Wrote %d rows to %s", len(hub), out_dir / "uscis_hub.parquet")
    return hub


if __name__ == "__main__":
    setup_logging()
    build()
