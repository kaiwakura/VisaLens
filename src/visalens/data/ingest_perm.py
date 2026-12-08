"""Ingest DOL PERM (permanent labor certification) disclosure files.

PERM certification is the first of three steps in most employment-based green card cases
(PERM -> I-140 petition -> I-485 / immigrant visa). A certified PERM is *not* a green card
approval; VisaLens labels it as "PERM labor certification" throughout.

DOL switched to a redesigned ETA-9089 form in mid-FY2024, and FY2014-FY2019 files use
older column names (JOB_INFO_*, *_9089). All layouts are mapped to one schema here.
Fields that exist only in the old layouts (the foreign worker's field of study and
current visa class) are kept where available and left missing otherwise.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from visalens.config import get_paths, load_config, setup_logging
from visalens.data.employer_names import normalize_series
from visalens.data.geography import normalize_state
from visalens.data.ingest_lca import (
    annualize,
    fein_last4,
    file_fiscal_year,
    find_disclosure_files,
    normalize_soc,
    read_disclosure,
)
from visalens.data.schemas import SchemaError

log = logging.getLogger(__name__)

# canonical name -> candidate source columns (old layout first, then new layout)
ALIASES: dict[str, list[str]] = {
    "case_number": ["CASE_NUMBER", "CASE_NO"],
    "case_status": ["CASE_STATUS"],
    "received_date": ["RECEIVED_DATE", "CASE_RECEIVED_DATE"],
    "decision_date": ["DECISION_DATE"],
    "employer_name": ["EMPLOYER_NAME", "EMP_BUSINESS_NAME"],
    "employer_city": ["EMPLOYER_CITY", "EMP_CITY"],
    "employer_state": ["EMPLOYER_STATE_PROVINCE", "EMPLOYER_STATE", "EMP_STATE"],
    "employer_fein": ["EMPLOYER_FEIN", "EMP_FEIN"],
    "employer_num_employees": ["EMPLOYER_NUM_EMPLOYEES", "EMP_NUM_PAYROLL"],
    "naics_code": [
        "NAICS_CODE",
        "NAICS_US_CODE",
        "2007_NAICS_US_CODE",
        "EMPLOYER_NAICS",
        "EMP_NAICS",
    ],
    "soc_code": ["PW_SOC_CODE", "PWD_SOC_CODE"],
    "soc_title": ["PW_SOC_TITLE", "PWD_SOC_TITLE"],
    "job_title": ["JOB_TITLE", "JOB_INFO_JOB_TITLE", "PW_JOB_TITLE_9089"],
    "wage_from": [
        "WAGE_OFFER_FROM",
        "WAGE_OFFER_FROM_9089",
        "WAGE_OFFERED_FROM_9089",
        "JOB_OPP_WAGE_FROM",
    ],
    "wage_unit": [
        "WAGE_OFFER_UNIT_OF_PAY",
        "WAGE_OFFER_UNIT_OF_PAY_9089",
        "WAGE_OFFERED_UNIT_OF_PAY_9089",
        "JOB_OPP_WAGE_PER",
    ],
    "worksite_state": ["WORKSITE_STATE", "JOB_INFO_WORK_STATE", "PRIMARY_WORKSITE_STATE"],
    "minimum_education": ["MINIMUM_EDUCATION", "JOB_INFO_EDUCATION"],
    "worker_education": ["FOREIGN_WORKER_EDUCATION", "FOREIGN_WORKER_INFO_EDUCATION"],
    "worker_major": ["FOREIGN_WORKER_INFO_MAJOR", "FOREIGN_WORKER_MAJOR"],
    "class_of_admission": ["CLASS_OF_ADMISSION", "FOREIGN_WORKER_CURRENT_CLASS"],
}
# The FY2024 new-form file has no SOC column, so occupation is optional.
REQUIRED = ["case_number", "case_status", "decision_date", "employer_name"]


def _pick(df: pd.DataFrame, candidates: list[str]) -> pd.Series:
    for col in candidates:
        if col in df.columns:
            return df[col]
    return pd.Series(pd.NA, index=df.index, dtype="object")


def read_perm_file(path: Path) -> pd.DataFrame:
    df = read_disclosure(path)
    missing = [k for k in REQUIRED if not any(c in df.columns for c in ALIASES[k])]
    if missing:
        raise SchemaError(f"{path.name}: cannot find columns for {missing}")
    out = pd.DataFrame({key: _pick(df, cols) for key, cols in ALIASES.items()})
    out["fiscal_year"] = file_fiscal_year(path.name)
    out["form_version"] = "new" if ("EMP_BUSINESS_NAME" in df.columns) else "old"
    out["source_file"] = path.name
    return out


def clean_perm(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ["case_number", "employer_name", "job_title", "soc_title", "worker_major"]:
        out[col] = out[col].astype("string").str.strip()
    out["case_status"] = (
        out["case_status"]
        .astype("string")
        .str.strip()
        .str.title()
        .str.replace(" - ", "-", regex=False)
    )
    out["decision_date"] = pd.to_datetime(out["decision_date"], errors="coerce")
    out["received_date"] = pd.to_datetime(out["received_date"], errors="coerce")
    out["employer_state"] = normalize_state(out["employer_state"])
    out["worksite_state"] = normalize_state(out["worksite_state"])
    out["employer_fein_last4"] = fein_last4(out["employer_fein"])
    out["employer_num_employees"] = pd.to_numeric(out["employer_num_employees"], errors="coerce")
    out["soc_code"] = out["soc_code"].map(normalize_soc)
    out["wage_annual"] = annualize(
        out["wage_from"],
        out["wage_unit"].astype("string").str.replace("Bi-Weekly", "BI-WEEKLY", case=False),
    )
    out["worker_major"] = out["worker_major"].str.upper()
    out["class_of_admission"] = out["class_of_admission"].astype("string").str.strip().str.upper()
    out["employer_key"] = normalize_series(out["employer_name"])
    out = out.drop(columns=["employer_fein", "wage_from", "wage_unit"])
    out = out.loc[out["employer_key"] != ""]
    return out.sort_values("decision_date").drop_duplicates("case_number", keep="last")


def build(raw_dir: Path | None = None, out_dir: Path | None = None) -> pd.DataFrame:
    paths = get_paths()
    raw_dir = raw_dir or paths.raw / "perm"
    out_dir = out_dir or paths.interim
    files = find_disclosure_files(
        raw_dir, ("PERM_Disclosure_Data_*FY*", "PERM_FY*"), load_config()["years"]["perm"]
    )
    if not files:
        raise FileNotFoundError(f"No PERM files in {raw_dir}; run scripts/download_data.sh")
    frames = []
    for path in files:
        frame = clean_perm(read_perm_file(path))
        log.info("%s: %d cases (%s form)", path.name, len(frame), frame["form_version"].iloc[0])
        frames.append(frame)
    perm = pd.concat(frames, ignore_index=True)
    perm = perm.sort_values("decision_date").drop_duplicates("case_number", keep="last")
    for col in [
        "case_status",
        "employer_state",
        "worksite_state",
        "form_version",
        "source_file",
        "class_of_admission",
        "minimum_education",
        "worker_education",
    ]:
        perm[col] = perm[col].astype("category")
    out_dir.mkdir(parents=True, exist_ok=True)
    perm.to_parquet(out_dir / "perm.parquet", index=False)
    log.info("Wrote %d PERM cases", len(perm))
    return perm


if __name__ == "__main__":
    setup_logging()
    build()
