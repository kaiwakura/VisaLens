"""Ingest DOL OFLC Labor Condition Application (LCA) disclosure files.

An LCA is the Department of Labor step that precedes an H-1B petition. A certified LCA is
*not* an approved H-1B petition: employers often file LCAs that never become petitions,
and one LCA can cover several workers. VisaLens therefore uses LCAs for occupation, wage
and worksite detail and keeps USCIS data as the source for petition outcomes.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from visalens.config import get_paths, load_config, setup_logging
from visalens.data.employer_names import normalize_series
from visalens.data.geography import normalize_state
from visalens.data.schemas import SchemaError

log = logging.getLogger(__name__)

# Canonical column -> candidate source columns. FY2020+ files use the first name; the
# FY2014-FY2019 annual "H-1B disclosure" files use older names (FY2014 has an LCA_CASE_
# prefix, FY2019 numbers its worksite and wage columns _1, _2, ...). Older-layout names
# follow DOL's record layouts and are re-checked against each file when it is read.
ALIASES: dict[str, list[str]] = {
    "CASE_NUMBER": ["CASE_NUMBER", "LCA_CASE_NUMBER"],
    "CASE_STATUS": ["CASE_STATUS", "STATUS"],
    "RECEIVED_DATE": ["RECEIVED_DATE", "CASE_SUBMITTED", "LCA_CASE_SUBMIT"],
    "DECISION_DATE": ["DECISION_DATE"],
    "VISA_CLASS": ["VISA_CLASS"],
    "JOB_TITLE": ["JOB_TITLE", "LCA_CASE_JOB_TITLE"],
    "SOC_CODE": ["SOC_CODE", "LCA_CASE_SOC_CODE"],
    "SOC_TITLE": ["SOC_TITLE", "SOC_NAME", "LCA_CASE_SOC_NAME"],
    "FULL_TIME_POSITION": ["FULL_TIME_POSITION", "FULL_TIME_POS"],
    "TOTAL_WORKER_POSITIONS": ["TOTAL_WORKER_POSITIONS", "TOTAL_WORKERS", "TOTAL WORKERS"],
    "NEW_EMPLOYMENT": ["NEW_EMPLOYMENT"],
    "CONTINUED_EMPLOYMENT": ["CONTINUED_EMPLOYMENT"],
    "CHANGE_PREVIOUS_EMPLOYMENT": ["CHANGE_PREVIOUS_EMPLOYMENT"],
    "NEW_CONCURRENT_EMPLOYMENT": ["NEW_CONCURRENT_EMPLOYMENT", "NEW_CONCURRENT_EMP"],
    "CHANGE_EMPLOYER": ["CHANGE_EMPLOYER"],
    "AMENDED_PETITION": ["AMENDED_PETITION"],
    "EMPLOYER_NAME": ["EMPLOYER_NAME", "LCA_CASE_EMPLOYER_NAME"],
    "EMPLOYER_CITY": ["EMPLOYER_CITY", "LCA_CASE_EMPLOYER_CITY"],
    "EMPLOYER_STATE": ["EMPLOYER_STATE", "LCA_CASE_EMPLOYER_STATE"],
    "EMPLOYER_POSTAL_CODE": ["EMPLOYER_POSTAL_CODE", "LCA_CASE_EMPLOYER_POSTAL_CODE"],
    "EMPLOYER_FEIN": ["EMPLOYER_FEIN"],
    "NAICS_CODE": ["NAICS_CODE", "NAIC_CODE", "LCA_CASE_NAICS_CODE"],
    "WORKSITE_CITY": ["WORKSITE_CITY", "WORKSITE_CITY_1", "LCA_CASE_WORKLOC1_CITY"],
    "WORKSITE_STATE": ["WORKSITE_STATE", "WORKSITE_STATE_1", "LCA_CASE_WORKLOC1_STATE"],
    "WAGE_RATE_OF_PAY_FROM": [
        "WAGE_RATE_OF_PAY_FROM",
        "WAGE_RATE_OF_PAY_FROM_1",
        "WAGE_RATE_OF_PAY",
        "LCA_CASE_WAGE_RATE_FROM",
    ],
    "WAGE_UNIT_OF_PAY": ["WAGE_UNIT_OF_PAY", "WAGE_UNIT_OF_PAY_1", "LCA_CASE_WAGE_RATE_UNIT"],
    "PREVAILING_WAGE": ["PREVAILING_WAGE", "PREVAILING_WAGE_1", "PW_1"],
    "PW_UNIT_OF_PAY": ["PW_UNIT_OF_PAY", "PW_UNIT_OF_PAY_1", "PW_UNIT_1"],
    "PW_WAGE_LEVEL": ["PW_WAGE_LEVEL", "PW_WAGE_LEVEL_1"],
    "H-1B_DEPENDENT": ["H-1B_DEPENDENT", "H1B_DEPENDENT", "H_1B_DEPENDENT"],
    "SECONDARY_ENTITY": ["SECONDARY_ENTITY", "SECONDARY_ENTITY_1"],
}
# Every file must provide these; the rest are filled with missing values when absent.
REQUIRED = [
    "CASE_NUMBER",
    "CASE_STATUS",
    "DECISION_DATE",
    "VISA_CLASS",
    "EMPLOYER_NAME",
    "EMPLOYER_STATE",
    "SOC_CODE",
    "TOTAL_WORKER_POSITIONS",
]
LCA_COLUMNS = list(ALIASES)
# Worker-type breakdown columns start in FY2017. Absent -> missing, not zero.
WORKER_COUNT_COLUMNS = [
    "TOTAL_WORKER_POSITIONS",
    "NEW_EMPLOYMENT",
    "CONTINUED_EMPLOYMENT",
    "CHANGE_PREVIOUS_EMPLOYMENT",
    "NEW_CONCURRENT_EMPLOYMENT",
    "CHANGE_EMPLOYER",
    "AMENDED_PETITION",
]

# Hours per year etc. used to annualize wages. 2,080 = 52 weeks x 40 hours, the DOL convention.
ANNUAL_MULTIPLIER = {"YEAR": 1, "MONTH": 12, "BI-WEEKLY": 26, "WEEK": 52, "HOUR": 2080}
# Annual wages outside this band are almost always unit-entry errors (e.g. an hourly
# rate typed as yearly). They are set to missing rather than guessed.
PLAUSIBLE_WAGE = (15_000, 1_500_000)

CATEGORY_COLUMNS = [
    "case_status",
    "visa_class",
    "employer_state",
    "worksite_state",
    "pw_wage_level",
    "source_file",
]

_SOC_PATTERN = re.compile(r"(\d{2})-?(\d{4})")


def normalize_soc(code: object) -> str | None:
    """Return a 6-digit SOC code formatted as '15-1252', or None if unparseable."""
    if code is None or (isinstance(code, float) and np.isnan(code)):
        return None
    match = _SOC_PATTERN.search(str(code).strip())
    return f"{match.group(1)}-{match.group(2)}" if match else None


def annualize(amount: pd.Series, unit: pd.Series) -> pd.Series:
    multiplier = unit.astype("string").str.upper().str.strip().map(ANNUAL_MULTIPLIER)
    # Older files sometimes hold a range ("60000 - 70000") or commas; take the lower bound.
    lower = amount.astype("string").str.replace(",", "", regex=False).str.extract(r"([\d.]+)")[0]
    annual = pd.to_numeric(lower, errors="coerce") * multiplier.astype("Float64")
    annual = pd.Series(annual.to_numpy(dtype="float64", na_value=np.nan), index=amount.index)
    low, high = PLAUSIBLE_WAGE
    return annual.where(annual.between(low, high))


def file_fiscal_year(name: str) -> int:
    """FY from names like LCA_Disclosure_Data_FY2021_Q3.xlsx or H-1B_Disclosure_Data_FY16.xlsx."""
    digits = re.search(r"FY(\d{4}|\d{2})(?!\d)", name).group(1)
    return int(digits) if len(digits) == 4 else 2000 + int(digits)


def read_disclosure(path: Path) -> pd.DataFrame:
    """Read a DOL workbook, or its compact copy from scripts/compact_dol_files.py."""
    if path.name.endswith((".csv.gz", ".csv.xz")):
        # Only empty cells are missing; "NA" can be a real value (e.g. a name).
        raw = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    else:
        raw = pd.read_excel(path, engine="calamine", dtype=str)
    raw.columns = [str(c).strip().upper() for c in raw.columns]
    # Some workbooks carry formatted but empty rows below the data.
    return raw.dropna(how="all").reset_index(drop=True)


def find_disclosure_files(raw_dir: Path, patterns: tuple[str, ...], years: list[int]) -> list[Path]:
    """Files matching the patterns within the year range, preferring compact copies."""
    first, last = years
    chosen: dict[str, Path] = {}
    for pattern in patterns:
        # Later extensions win, so a compact copy replaces its workbook.
        for ext in (".xlsx", ".csv.gz", ".csv.xz"):
            for p in raw_dir.glob(pattern + ext):
                if first <= file_fiscal_year(p.name) <= last:
                    chosen[p.name.removesuffix(ext)] = p
    return [chosen[k] for k in sorted(chosen)]


def fein_last4(fein: pd.Series) -> pd.Series:
    # Spreadsheet readers can turn a numeric FEIN into "123456789.0"; drop that first.
    digits = fein.astype("string").str.replace(r"\.0+$", "", regex=True)
    return digits.str.replace(r"\D", "", regex=True).str[-4:]


def read_lca_file(path: Path) -> pd.DataFrame:
    raw = read_disclosure(path)
    found = {
        key: next((c for c in cands if c in raw.columns), None) for key, cands in ALIASES.items()
    }
    missing = [key for key in REQUIRED if found[key] is None]
    if missing:
        raise SchemaError(f"{path.name}: cannot find columns for {missing}")
    df = pd.DataFrame(index=raw.index)
    for key, col in found.items():
        if col is None:
            df[key] = pd.NA
        elif key in WORKER_COUNT_COLUMNS:
            df[key] = raw[col].fillna("0")  # present but blank means none of that type
        else:
            df[key] = raw[col]
    absent = [key for key, col in found.items() if col is None]
    if absent:
        log.info("%s: columns not in this layout: %s", path.name, ", ".join(absent))
    df["fiscal_year"] = file_fiscal_year(path.name)
    df["source_file"] = path.name
    return df


def clean_lca(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "case_number": df["CASE_NUMBER"].str.strip(),
            "fiscal_year": df["fiscal_year"].astype("int16"),
            "case_status": df["CASE_STATUS"]
            .str.strip()
            .str.title()
            .str.replace(" - ", "-", regex=False),
            "visa_class": df["VISA_CLASS"].str.strip(),
            "received_date": pd.to_datetime(df["RECEIVED_DATE"], errors="coerce"),
            "decision_date": pd.to_datetime(df["DECISION_DATE"], errors="coerce"),
            "employer_name": df["EMPLOYER_NAME"].str.strip(),
            "employer_city": df["EMPLOYER_CITY"].str.strip().str.upper(),
            "employer_state": normalize_state(df["EMPLOYER_STATE"]),
            "employer_fein_last4": fein_last4(df["EMPLOYER_FEIN"]),
            "naics_code": df["NAICS_CODE"].str.extract(r"^(\d{2,6})")[0],
            "job_title": df["JOB_TITLE"].str.strip().str.upper(),
            "soc_code": df["SOC_CODE"].map(normalize_soc),
            "soc_title": df["SOC_TITLE"].str.strip(),
            "full_time": df["FULL_TIME_POSITION"].str.upper().str.startswith("Y"),
            "worksite_city": df["WORKSITE_CITY"].str.strip().str.upper(),
            "worksite_state": normalize_state(df["WORKSITE_STATE"]),
            "pw_wage_level": df["PW_WAGE_LEVEL"]
            .str.strip()
            .str.upper()
            .str.replace(r"^LEVEL\s+", "", regex=True)
            .replace({"N/A": pd.NA}),
            "h1b_dependent": df["H-1B_DEPENDENT"].str.upper().str.startswith("Y"),
            "secondary_entity": df["SECONDARY_ENTITY"].str.upper().str.startswith("Y"),
            "source_file": df["source_file"],
        }
    )
    count_map = {
        "TOTAL_WORKER_POSITIONS": "workers_total",
        "NEW_EMPLOYMENT": "workers_new_employment",
        "CONTINUED_EMPLOYMENT": "workers_continued",
        "CHANGE_PREVIOUS_EMPLOYMENT": "workers_change_same_employer",
        "NEW_CONCURRENT_EMPLOYMENT": "workers_new_concurrent",
        "CHANGE_EMPLOYER": "workers_change_employer",
        "AMENDED_PETITION": "workers_amended",
    }
    for src, dst in count_map.items():
        # Caps entry errors; only 11 of 7.5M LCAs reach 500 positions and 99.9% have <= 80.
        out[dst] = pd.to_numeric(df[src], errors="coerce").clip(0, 500).astype("Int16")
    out["wage_annual"] = annualize(df["WAGE_RATE_OF_PAY_FROM"], df["WAGE_UNIT_OF_PAY"])
    out["prevailing_wage_annual"] = annualize(df["PREVAILING_WAGE"], df["PW_UNIT_OF_PAY"])
    out["employer_key"] = normalize_series(out["employer_name"])
    out = out.loc[out["employer_key"] != ""]
    # A case can reappear in a later quarter (e.g. certified, then withdrawn). Keep the
    # latest decision so each LCA is counted once.
    out = out.sort_values(["decision_date", "fiscal_year"]).drop_duplicates(
        "case_number", keep="last"
    )
    return out.reset_index(drop=True)


def build(raw_dir: Path | None = None, out_dir: Path | None = None) -> pd.DataFrame:
    paths = get_paths()
    raw_dir = raw_dir or paths.raw / "lca"
    out_dir = out_dir or paths.interim
    files = find_disclosure_files(
        raw_dir, ("LCA_Disclosure_Data_FY*_Q?", "H-1B_*FY*"), load_config()["years"]["lca"]
    )
    if not files:
        raise FileNotFoundError(f"No LCA files in {raw_dir}; run scripts/download_data.sh")
    frames = []
    for path in files:
        frame = clean_lca(read_lca_file(path))
        log.info("%s: %d cases", path.name, len(frame))
        frames.append(frame)
    lca = pd.concat(frames, ignore_index=True)
    lca = lca.sort_values("decision_date").drop_duplicates("case_number", keep="last")
    for col in CATEGORY_COLUMNS:
        lca[col] = lca[col].astype("category")
    out_dir.mkdir(parents=True, exist_ok=True)
    lca.to_parquet(out_dir / "lca.parquet", index=False)
    log.info("Wrote %d LCA cases", len(lca))
    return lca


if __name__ == "__main__":
    setup_logging()
    build()
