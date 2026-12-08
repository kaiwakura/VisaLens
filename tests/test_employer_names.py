import pandas as pd
import pytest

from visalens.data.employer_names import (
    display_name,
    normalize_employer_name,
    normalize_series,
    readable_name,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Google LLC", "GOOGLE"),
        ("GOOGLE, L.L.C.", "GOOGLE"),
        ("The Boeing Company", "BOEING"),
        ("Amazon.com Services LLC", "AMAZON COM SERVICES"),
        ("Amazon Web Services, Inc.", "AMAZON WEB SERVICES"),
        ("CITIBANK N.A.", "CITIBANK"),
        ("Ernst & Young U.S. LLP", "ERNST YOUNG US"),
        ("ERNST YOUNG US", "ERNST YOUNG US"),
        ("JPMorgan Chase & Co.", "JPMORGAN CHASE"),
        ("COGNIZANT TECH SOLNS US", "COGNIZANT TECHNOLOGY SOLUTIONS US"),
        ("Univ. of Washington", "UNIVERSITY WASHINGTON"),
        ("Acme Corp d/b/a Rocket Labs", "ACME"),
        ("Société Générale", "SOCIETE GENERALE"),
    ],
)
def test_normalize_known_variants(raw, expected):
    assert normalize_employer_name(raw) == expected


def test_sibling_entities_stay_distinct():
    a = normalize_employer_name("Amazon.com Services LLC")
    b = normalize_employer_name("Amazon Web Services Inc")
    assert a != b


@pytest.mark.parametrize("missing", [None, float("nan"), "", "   "])
def test_missing_names_normalize_to_empty(missing):
    assert normalize_employer_name(missing) == ""


def test_name_that_is_only_a_suffix_is_kept():
    assert normalize_employer_name("INC") == "INC"


def test_normalize_series_handles_nulls():
    out = normalize_series(pd.Series(["Google LLC", None, "Google, Inc."]))
    assert out.tolist() == ["GOOGLE", "", "GOOGLE"]


def test_display_name_uses_most_common_spelling():
    assert display_name(pd.Series(["Acme Inc", "ACME INC", "Acme Inc"])) == "Acme Inc"


def test_html_entities_from_dol_files_are_decoded():
    assert normalize_employer_name("JPMORGAN CHASE &AMP; CO.") == normalize_employer_name(
        "JPMorgan Chase & Co"
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("MICROSOFT CORPORATION", "Microsoft Corporation"),
        ("UNIVERSITY OF WASHINGTON", "University of Washington"),
        ("JPMORGAN CHASE & CO", "JPMorgan Chase & Co"),
        ("NVIDIA CORPORATION", "NVIDIA Corporation"),
        ("ERNST & YOUNG U S LLP", "Ernst & Young US LLP"),
        ("KPMG LLP", "KPMG LLP"),
        ("MCKINSEY & COMPANY INC", "McKinsey & Company Inc"),
        ("MACY'S INC", "Macy's Inc"),
        ("AMAZON.COM SERVICES LLC", "Amazon.com Services LLC"),
        ("VanCuren Services, Inc.", "VanCuren Services, Inc."),
    ],
)
def test_readable_name(raw, expected):
    assert readable_name(raw) == expected


def test_readable_name_missing():
    assert readable_name(None) == ""
    assert readable_name(float("nan")) == ""
