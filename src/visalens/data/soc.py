"""Harmonize SOC 2010 occupation codes to SOC 2018.

DOL disclosure files switched from SOC 2010 to SOC 2018 codes during FY2021-FY2023
(for example "Software Developers, Applications" 15-1132 became "Software Developers"
15-1252). The major and occupation filters use the NCES CIP-SOC 2018 crosswalk, so older
filings must be mapped to 2018 codes or they silently drop out of filtered views.

The mapping comes from the official BLS "2010 to 2018 SOC crosswalk". Where one 2010 code
splits into several 2018 codes, the code is assigned to the 2018 code that holds the most
filings after the switch (a documented, data-based tie-break, not a guess per filing).
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from visalens.data.ingest_lca import normalize_soc

log = logging.getLogger(__name__)

CROSSWALK_FILE = "soc_2010_to_2018_crosswalk.xlsx"


def load_soc_crosswalk(path: Path) -> pd.DataFrame:
    """Read the BLS crosswalk; the header row sits below a title block."""
    raw = pd.read_excel(path, header=None, dtype=str, engine="calamine")
    header_row = next(
        i
        for i, row in raw.iterrows()
        if any(str(v).strip().lower() == "2010 soc code" for v in row.to_numpy())
    )
    df = raw.iloc[header_row + 1 :].copy()
    df.columns = [str(c).strip().lower() for c in raw.iloc[header_row]]
    out = pd.DataFrame(
        {
            "soc_2010": df["2010 soc code"].map(normalize_soc),
            "soc_2018": df["2018 soc code"].map(normalize_soc),
        }
    ).dropna()
    return out.drop_duplicates().reset_index(drop=True)


def soc_2010_to_2018_map(crosswalk: pd.DataFrame, codes_2018_volume: pd.Series) -> pd.Series:
    """One 2018 code per 2010 code.

    ``codes_2018_volume`` counts filings per SOC code in years that already use SOC 2018;
    it breaks ties when a 2010 code splits. Unseen targets count as zero, and remaining
    ties go to the lowest code so the result is deterministic.
    """
    cw = crosswalk.assign(volume=crosswalk["soc_2018"].map(codes_2018_volume).fillna(0))
    cw = cw.sort_values(["soc_2010", "volume", "soc_2018"], ascending=[True, False, True])
    return cw.drop_duplicates("soc_2010").set_index("soc_2010")["soc_2018"]


def harmonize(codes: pd.Series, mapping: pd.Series, codes_2018: set[str]) -> pd.Series:
    """Keep codes that are valid SOC 2018 codes; map the rest through ``mapping``."""
    keep = codes.isin(codes_2018)
    return codes.where(keep, codes.map(mapping)).where(lambda s: s.notna(), codes)


def harmonize_frames(
    frames: dict[str, pd.DataFrame], crosswalk_path: Path, first_2018_year: int = 2023
) -> bool:
    """Rewrite ``soc_code`` in place in every frame that has one. Returns False if skipped."""
    if not crosswalk_path.exists():
        log.warning(
            "SOC crosswalk %s missing: pre-FY2023 SOC 2010 codes are not harmonized, so "
            "occupation filters miss older filings. Run scripts/download_data.sh.",
            crosswalk_path.name,
        )
        return False
    cw = load_soc_crosswalk(crosswalk_path)
    codes_2018 = set(cw["soc_2018"])
    volume = pd.concat(
        [
            f.loc[f["fiscal_year"] >= first_2018_year, "soc_code"]
            for f in frames.values()
            if "soc_code" in f and "fiscal_year" in f
        ]
    ).value_counts()
    mapping = soc_2010_to_2018_map(cw, volume)
    for name, frame in frames.items():
        if "soc_code" not in frame:
            continue
        # Map the few hundred distinct codes, not millions of rows, to keep memory low.
        original = frame["soc_code"].astype("category")
        uniques = pd.Series(original.cat.categories.astype(str), index=original.cat.categories)
        lookup = harmonize(uniques, mapping, codes_2018)
        frame["soc_code"] = original.map(lookup).astype("category")
        changed = (original.cat.codes >= 0) & (
            frame["soc_code"].astype(str).to_numpy() != original.astype(str).to_numpy()
        )
        log.info("%s: %.1f%% of SOC codes mapped from SOC 2010 to 2018", name, 100 * changed.mean())
    return True
