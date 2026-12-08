"""SOC 2010 -> 2018 harmonization."""

from __future__ import annotations

import pandas as pd

from visalens.data import soc


def _crosswalk_xlsx(path):
    rows = [
        ["2010 to 2018 SOC crosswalk", None, None, None],
        [None, None, None, None],
        ["2010 SOC Code", "2010 SOC Title", "2018 SOC Code", "2018 SOC Title"],
        ["15-1132", "Software Developers, Applications", "15-1252", "Software Developers"],
        ["15-1121", "Computer Systems Analysts", "15-1211", "Computer Systems Analysts"],
        ["15-1199", "Computer Occupations, All Other", "15-1299", "Computer Occ, All Other"],
        ["15-1199", "Computer Occupations, All Other", "15-1253", "Software QA Analysts"],
        ["11-1021", "General and Operations Managers", "11-1021", "General and Ops Managers"],
    ]
    pd.DataFrame(rows).to_excel(path, header=False, index=False)


def test_load_crosswalk_finds_header_below_title(tmp_path):
    path = tmp_path / soc.CROSSWALK_FILE
    _crosswalk_xlsx(path)
    cw = soc.load_soc_crosswalk(path)
    assert list(cw.columns) == ["soc_2010", "soc_2018"]
    assert len(cw) == 5


def test_split_codes_go_to_the_busiest_2018_code(tmp_path):
    path = tmp_path / soc.CROSSWALK_FILE
    _crosswalk_xlsx(path)
    lca = pd.DataFrame(
        {
            "fiscal_year": [2019, 2019, 2020, 2024, 2024, 2024, 2019],
            "soc_code": ["15-1132", "15-1199", "11-1021", "15-1253", "15-1253", "15-1299", None],
        }
    )
    frames = {"lca": lca}
    assert soc.harmonize_frames(frames, path)
    out = frames["lca"]
    assert out["soc_code"].tolist()[:6] == [
        "15-1252",
        "15-1253",  # split code: 2 later filings vs 1
        "11-1021",  # unchanged code kept
        "15-1253",
        "15-1253",
        "15-1299",
    ]
    assert pd.isna(out["soc_code"].iloc[6])


def test_missing_crosswalk_leaves_codes_untouched(tmp_path):
    frames = {"lca": pd.DataFrame({"fiscal_year": [2019], "soc_code": ["15-1132"]})}
    assert not soc.harmonize_frames(frames, tmp_path / "missing.xlsx")
    assert frames["lca"]["soc_code"].tolist() == ["15-1132"]
