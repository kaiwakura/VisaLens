import numpy as np
import pandas as pd
import pytest

from visalens.data.ingest_lca import annualize, clean_lca, normalize_soc
from visalens.data.ingest_uscis import clean_hub, naics_sectors, read_hub_file
from visalens.data.schemas import SchemaError

HEADER = (
    "Employer (Petitioner) Name,Fiscal Year   ,Industry (NAICS) Code,Measure Names,"
    "Petitioner City,Petitioner State,Petitioner Zip Code,Tax ID,Line by line,"
    "Measure Values\n"
)
MEASURES = [
    "New Employment",
    "Continuation",
    "Change with Same Employer",
    "New Concurrent",
    "Change of Employer",
    "Amended",
]


def _hub_csv(tmp_path, rows):
    lines = [HEADER]
    for name, line_id, values in rows:
        for i, m in enumerate(MEASURES):
            for j, outcome in enumerate(("Approval", "Denial")):
                lines.append(
                    f"{name},2024,54 - Professional Services,{m} {outcome},SEATTLE,WA,"
                    f'98101,1234,"{line_id}","{values[i * 2 + j]:,}"\n'
                )
    path = tmp_path / "h1b_hub_fy2024.csv"
    path.write_text("".join(lines))
    return path


def test_hub_pivot_and_initial_continuing_families(tmp_path):
    values = [1000, 2, 30, 0, 4, 0, 5, 1, 6, 0, 7, 0]  # NE, Cont, CSE, NC, COE, Amended
    wide = read_hub_file(_hub_csv(tmp_path, [("ACME INC", "1", values)]))
    clean = clean_hub(wide)
    row = clean.iloc[0]
    assert row["new_employment_approval"] == 1000  # thousands separator parsed
    assert row["initial_approval"] == 1000 + 5 + 6  # new emp + new concurrent + change emp
    assert row["initial_denial"] == 2 + 1
    assert row["continuing_approval"] == 30 + 4 + 7
    assert row["naics2"] == "54"
    assert row["employer_key"] == "ACME"


def test_hub_drops_all_zero_and_unnamed_rows(tmp_path):
    zeros = [0] * 12
    wide = read_hub_file(_hub_csv(tmp_path, [("ACME", "1", zeros), (" ", "2", [1] * 12)]))
    assert clean_hub(wide).empty


def test_hub_rejects_unexpected_schema(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("Employer,Year\nA,2024\n")
    with pytest.raises(SchemaError):
        read_hub_file(path)


def test_naics_sector_labels_handle_ranges():
    raw = pd.DataFrame({"naics_raw": ["31 - 33 - Manufacturing", "54 - Professional", ""]})
    out = naics_sectors(raw).set_index("naics2")["sector"].to_dict()
    assert out == {"31": "Manufacturing", "54": "Professional"}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("15-1252.00", "15-1252"),
        ("15-1252", "15-1252"),
        ("151252", "15-1252"),
        (" 15-1132 ", "15-1132"),
        ("N/A", None),
        (None, None),
        (np.nan, None),
    ],
)
def test_normalize_soc(raw, expected):
    assert normalize_soc(raw) == expected


def test_annualize_wages_and_reject_implausible_values():
    amount = pd.Series(["50", "8000", "150000", "150000", "3"])
    unit = pd.Series(["Hour", "Month", "Year", "Hour", "Year"])
    out = annualize(amount, unit)
    assert out.iloc[0] == 104_000
    assert out.iloc[1] == 96_000
    assert out.iloc[2] == 150_000
    assert np.isnan(out.iloc[3])  # $150k per hour is a unit error
    assert np.isnan(out.iloc[4])


def _lca_raw(**overrides):
    base = {
        "CASE_NUMBER": "I-200-1",
        "CASE_STATUS": "Certified",
        "RECEIVED_DATE": "2024-01-02",
        "DECISION_DATE": "2024-01-09",
        "VISA_CLASS": "H-1B",
        "JOB_TITLE": "Software Engineer",
        "SOC_CODE": "15-1252.00",
        "SOC_TITLE": "Software Developers",
        "FULL_TIME_POSITION": "Y",
        "TOTAL_WORKER_POSITIONS": "1",
        "NEW_EMPLOYMENT": "1",
        "CONTINUED_EMPLOYMENT": "0",
        "CHANGE_PREVIOUS_EMPLOYMENT": "0",
        "NEW_CONCURRENT_EMPLOYMENT": "0",
        "CHANGE_EMPLOYER": "0",
        "AMENDED_PETITION": "0",
        "EMPLOYER_NAME": "Acme, Inc.",
        "EMPLOYER_CITY": "Seattle",
        "EMPLOYER_STATE": "WA",
        "EMPLOYER_POSTAL_CODE": "98101",
        "NAICS_CODE": "541511",
        "WORKSITE_CITY": "Seattle",
        "WORKSITE_STATE": "WA",
        "WAGE_RATE_OF_PAY_FROM": "120000",
        "WAGE_RATE_OF_PAY_TO": "",
        "WAGE_UNIT_OF_PAY": "Year",
        "PREVAILING_WAGE": "100000",
        "PW_UNIT_OF_PAY": "Year",
        "PW_WAGE_LEVEL": "II",
        "EMPLOYER_FEIN": "91-1234567",
        "H-1B_DEPENDENT": "No",
        "SECONDARY_ENTITY": "No",
        "fiscal_year": 2024,
        "source_file": "LCA_Disclosure_Data_FY2024_Q2.xlsx",
    }
    base.update(overrides)
    return base


def test_clean_lca_keeps_latest_decision_per_case():
    raw = pd.DataFrame(
        [
            _lca_raw(),
            _lca_raw(CASE_STATUS="Certified - Withdrawn", DECISION_DATE="2024-05-01"),
            _lca_raw(CASE_NUMBER="I-200-2", EMPLOYER_NAME=""),
        ]
    )
    out = clean_lca(raw)
    assert len(out) == 1  # duplicate case collapsed, unnamed employer dropped
    row = out.iloc[0]
    assert row["case_status"] == "Certified-Withdrawn"
    assert row["employer_key"] == "ACME"
    assert row["employer_fein_last4"] == "4567"
    assert row["soc_code"] == "15-1252"
    assert row["wage_annual"] == 120_000


def test_annualize_reads_older_range_format():
    from visalens.data.ingest_lca import annualize

    out = annualize(pd.Series(["60,000 - 70,000", None]), pd.Series(["Year", "Year"]))
    assert out.iloc[0] == 60_000
    assert np.isnan(out.iloc[1])


def test_fiscal_year_from_old_and_new_file_names():
    from visalens.data.ingest_lca import file_fiscal_year

    assert file_fiscal_year("LCA_Disclosure_Data_FY2021_Q3.xlsx") == 2021
    assert file_fiscal_year("H-1B_Disclosure_Data_FY16.xlsx") == 2016
    assert file_fiscal_year("H-1B_FY14_Q4.xlsx") == 2014
    assert file_fiscal_year("PERM_Disclosure_Data_FY2018_EOY.xlsx") == 2018


def test_read_older_lca_layout_maps_columns_and_keeps_missing_counts(tmp_path):
    pytest.importorskip("openpyxl")
    from visalens.data.ingest_lca import read_lca_file

    # FY2016-style column names; no worker-type breakdown and no FEIN.
    old = pd.DataFrame(
        {
            "CASE_NUMBER": ["I-200-16001-000001"],
            "CASE_STATUS": ["CERTIFIED"],
            "CASE_SUBMITTED": ["2015-12-01"],
            "DECISION_DATE": ["2015-12-07"],
            "VISA_CLASS": ["H-1B"],
            "EMPLOYER_NAME": ["ACME, INC."],
            "EMPLOYER_STATE": ["WA"],
            "SOC_CODE": ["15-1132"],
            "SOC_NAME": ["SOFTWARE DEVELOPERS, APPLICATIONS"],
            "TOTAL_WORKERS": ["2"],
            "WAGE_RATE_OF_PAY": ["100000 - 120000"],
            "WAGE_UNIT_OF_PAY": ["Year"],
            "PW_WAGE_LEVEL": ["Level II"],
            "WORKSITE_STATE": ["WA"],
        }
    )
    path = tmp_path / "H-1B_Disclosure_Data_FY16.xlsx"
    old.to_excel(path, index=False)
    out = clean_lca(read_lca_file(path))
    row = out.iloc[0]
    assert row["fiscal_year"] == 2016
    assert row["workers_total"] == 2
    assert pd.isna(row["workers_new_employment"])  # not published before FY2017
    assert row["wage_annual"] == 100_000
    assert row["pw_wage_level"] == "II"
    assert row["soc_title"] == "SOFTWARE DEVELOPERS, APPLICATIONS"


def test_read_lca_file_rejects_missing_required_columns(tmp_path):
    pytest.importorskip("openpyxl")
    from visalens.data.ingest_lca import read_lca_file

    path = tmp_path / "LCA_Disclosure_Data_FY2020_Q1.xlsx"
    pd.DataFrame({"CASE_NUMBER": ["x"]}).to_excel(path, index=False)
    with pytest.raises(SchemaError):
        read_lca_file(path)
