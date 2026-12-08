"""Reference data: CIP-SOC crosswalk, O*NET titles, DHS STEM list and SEVP OPT/CPT tables.

These tables connect academic majors (CIP codes) to occupations (SOC codes) and provide
the only official employer-named OPT/CPT figures that exist publicly: ICE's annual
"Top 200 employers" lists. Those lists cover just 200 employer *brand names* per program,
so they are stored as-is and never extrapolated to other employers.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd
import pdfplumber

from visalens.config import get_paths, setup_logging
from visalens.data.ingest_lca import normalize_soc

log = logging.getLogger(__name__)

_CIP = re.compile(r"\b(\d{2}\.\d{4})\b")


def _cip(code: object) -> str | None:
    """Format CIP codes consistently as 'NN.NNNN' (Excel stores 1.0 for 01.0000)."""
    if code is None or pd.isna(code):
        return None
    text = str(code).strip()
    if re.fullmatch(r"\d{1,2}\.\d{1,4}", text):
        major, minor = text.split(".")
        return f"{int(major):02d}.{minor.ljust(4, '0')}"
    return None


def load_cip_soc(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="CIP-SOC", engine="calamine", dtype=str)
    out = pd.DataFrame(
        {
            "cip_code": df["CIP2020Code"].map(_cip),
            "cip_title": df["CIP2020Title"].str.strip().str.rstrip("."),
            "soc_code": df["SOC2018Code"].map(normalize_soc),
            "soc_title": df["SOC2018Title"].str.strip(),
        }
    )
    out = out.dropna(subset=["cip_code", "soc_code"])
    matched = (out["soc_code"] != "99-9999") & (out["cip_code"] != "99.9999")
    return out.loc[matched].drop_duplicates(["cip_code", "soc_code"])


def load_onet_titles(
    occupation_path: Path, reported_path: Path, job_titles_path: Path | None
) -> pd.DataFrame:
    """Job title -> 6-digit SOC lookup used to standardize user-entered job titles."""
    occ = pd.read_csv(occupation_path)
    frames = [
        pd.DataFrame(
            {
                "title": occ["Title"],
                "onet_code": occ["O*NET-SOC Code"],
                "title_source": "onet_occupation",
            }
        )
    ]
    rep = pd.read_csv(reported_path)
    frames.append(
        pd.DataFrame(
            {
                "title": rep["Reported Job Title"],
                "onet_code": rep["O*NET-SOC Code"],
                "title_source": "onet_reported_title",
            }
        )
    )
    if job_titles_path is not None and job_titles_path.exists():
        alt = pd.read_csv(job_titles_path)
        title_col = next(c for c in alt.columns if "Title" in c and c != "Title")
        frames.append(
            pd.DataFrame(
                {
                    "title": alt[title_col],
                    "onet_code": alt["O*NET-SOC Code"],
                    "title_source": "onet_job_title",
                }
            )
        )
    titles = pd.concat(frames, ignore_index=True).dropna()
    titles["soc_code"] = titles["onet_code"].map(normalize_soc)
    titles["title_norm"] = (
        titles["title"]
        .str.upper()
        .str.replace(r"[^A-Z0-9 ]", " ", regex=True)
        .str.split()
        .str.join(" ")
    )
    soc_titles = (
        occ.assign(soc_code=occ["O*NET-SOC Code"].map(normalize_soc))
        .sort_values("O*NET-SOC Code")
        .drop_duplicates("soc_code")[["soc_code", "Title"]]
    )
    titles = titles.merge(
        soc_titles.rename(columns={"Title": "soc_title"}), on="soc_code", how="left"
    )
    return titles.drop_duplicates(["title_norm", "soc_code"]).reset_index(drop=True)


def load_stem_list(path: Path) -> pd.DataFrame:
    """CIP codes on the DHS STEM Designated Degree Program List (STEM OPT eligibility)."""
    rows = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            for line in (page.extract_text() or "").splitlines():
                match = re.match(r"^\d{2}\s+(\d{2}\.\d{4})\s+(.+)$", line.strip())
                if match:
                    rows.append((match.group(1), match.group(2).strip().rstrip(".")))
    out = pd.DataFrame(rows, columns=["cip_code", "cip_title"]).drop_duplicates("cip_code")
    if len(out) < 300:
        raise ValueError(f"Parsed only {len(out)} STEM CIP codes from {path.name}")
    return out


def _to_int(value: object) -> int | None:
    # Some ICE PDFs split digits with a space ("3 73" for 373).
    text = re.sub(r"[,\s]", "", str(value or ""))
    return int(text) if text.isdigit() else None


# ICE published employer lists for 2017-2019 and 2024 only; OPT for 2003-2019 also
# exists as one cumulative list.
CPT_LISTS = [
    ("2017_top200_cpt-students.pdf", 2017),
    ("2018_top200_cpt-students.pdf", 2018),
    ("2019_top200_cpt-students.pdf", 2019),
    ("2024_Top200_EmployersCPT_Students.pdf", 2024),
]
OPT_LISTS = [
    ("2017_top200_stem-opt-students.pdf", 2017, "year"),
    ("2018_top200_stem-opt-students.pdf", 2018, "year"),
    ("2019_top200_stem-opt-students.pdf", 2019, "year"),
    ("2024_Top200_Employers_OPT_STEM_OPT_Students.pdf", 2024, "year"),
    ("2003-2019_top200_prepost-opt-students.pdf", 2019, "cumulative"),
]


def load_sevp_top_employers(
    path: Path, program: str, year: int, scope: str = "year"
) -> pd.DataFrame:
    """Parse an ICE "Top 200 employers" PDF table into tidy rows.

    ``scope`` is "year" for a single calendar year or "cumulative" for ICE's multi-year
    lists (one count per employer, ending in ``year``).
    """
    rows = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            for table in page.extract_tables():
                for row in table:
                    if not row or not row[0] or row[0].startswith("Top 200"):
                        continue
                    name, cells = row[0].strip(), list(row[1:])
                    # A long name can spill into the count cell ("TECHNOLOGI" | "E 48").
                    spill = re.match(r"^([^\d]+?)\s+(\d[\d,\s]*)$", str(cells[0] or ""))
                    if spill:
                        name, cells[0] = name + spill.group(1), spill.group(2)
                    values = [_to_int(v) for v in cells]
                    if program == "OPT":
                        total, opt, stem = [*values, None, None, None][:3]
                        rows.append(
                            {
                                "sevp_name": name,
                                "opt_or_stem_opt": total,
                                "opt": opt,
                                "stem_opt": stem,
                            }
                        )
                    else:
                        rows.append({"sevp_name": name, "cpt": values[0]})
    out = pd.DataFrame(rows)
    out.insert(0, "calendar_year", year)
    out.insert(1, "scope", scope)
    out.insert(2, "rank", range(1, len(out) + 1))
    if not 190 <= len(out) <= 210:
        raise ValueError(f"{path.name}: expected about 200 employers, parsed {len(out)}")
    return out


def load_sevp_national(path: Path) -> pd.DataFrame:
    """Annual national OPT, STEM OPT and CPT authorizations (2007-2024)."""
    with pdfplumber.open(path) as pdf:
        text = pdf.pages[0].extract_text()
    years = [int(y) for y in re.findall(r"\b(20\d{2})\b", text.splitlines()[1])][-18:]
    series = {}
    for label, key in (("OPT ", "opt"), ("STEM OPT ", "stem_opt"), ("CPT ", "cpt")):
        line = next(ln for ln in text.splitlines() if re.match(rf"^{label}\d[\d,]*\s", ln))
        numbers = [_to_int(n) for n in re.findall(r"\d[\d,]*", line)][-len(years) :]
        series[key] = numbers
    return pd.DataFrame({"calendar_year": years, **series})


def build() -> dict[str, pd.DataFrame]:
    paths = get_paths()
    raw, out_dir = paths.raw, paths.processed
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "cip_soc": load_cip_soc(raw / "crosswalk" / "CIP2020_SOC2018_Crosswalk.xlsx"),
        "onet_titles": load_onet_titles(
            raw / "onet" / "occupation_data.csv",
            raw / "onet" / "sample_of_reported_titles.csv",
            raw / "onet" / "job_titles.csv",
        ),
        "stem_cip": load_stem_list(raw / "sevp" / "stemList2024.pdf"),
        "sevp_top_opt": pd.concat(
            [
                load_sevp_top_employers(raw / "sevp" / f, "OPT", y, scope)
                for f, y, scope in OPT_LISTS
            ],
            ignore_index=True,
        ),
        "sevp_top_cpt": pd.concat(
            [load_sevp_top_employers(raw / "sevp" / f, "CPT", y) for f, y in CPT_LISTS],
            ignore_index=True,
        ),
        "sevp_national": load_sevp_national(raw / "sevp" / "AnnualOPT_STEM_OPT_CPT_2007_2024.pdf"),
    }
    for name, df in tables.items():
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
        log.info("%s: %d rows", name, len(df))
    return tables


if __name__ == "__main__":
    setup_logging()
    build()
