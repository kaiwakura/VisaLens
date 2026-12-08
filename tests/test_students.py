"""Student employment records: annual ICE lists, gaps and the cumulative list."""

import pandas as pd

from visalens.analytics.students import (
    annual_series,
    listed_years,
    student_employment,
)


def _cpt(rows):
    return pd.DataFrame(rows, columns=["calendar_year", "scope", "rank", "sevp_name", "cpt"])


def _opt(rows):
    return pd.DataFrame(
        rows,
        columns=[
            "calendar_year",
            "scope",
            "rank",
            "sevp_name",
            "opt_or_stem_opt",
            "opt",
            "stem_opt",
        ],
    )


EMPTY_CPT = _cpt([])
EMPTY_OPT = _opt([])


def test_not_listed():
    se = student_employment(EMPTY_CPT, EMPTY_OPT)
    assert se.status == "Not listed"
    assert not se.listed
    assert se.latest("cpt") is None


def test_recent_and_latest_year():
    se = student_employment(
        _cpt([(2017, "year", 40, "Acme", 120), (2024, "year", 12, "Acme", 300)]), EMPTY_OPT
    )
    assert se.status == "Recent"
    latest = se.latest("cpt")
    assert (latest.year, latest.students, latest.rank) == (2024, 300, 12)
    assert listed_years(se, "cpt") == "2017, 2024"


def test_historical_only():
    se = student_employment(_cpt([(2018, "year", 90, "Acme", 80)]), EMPTY_OPT)
    assert se.status == "Historical"


def test_two_ice_names_in_one_year_are_summed():
    se = student_employment(
        _cpt([(2019, "year", 50, "SAP", 100), (2019, "year", 120, "SAP America, Inc", 40)]),
        EMPTY_OPT,
    )
    assert se.cpt[2019].students == 140
    assert se.cpt[2019].rank == 50
    assert se.ice_names == ("SAP", "SAP America, Inc")


def test_missing_years_are_unknown_not_zero():
    se = student_employment(_cpt([(2017, "year", 40, "Acme", 120)]), EMPTY_OPT)
    s = annual_series(se, "cpt")
    assert list(s["year"]) == [2017, 2018, 2019, 2024]  # 2020-2023 were never published
    assert s.loc[s["year"] == 2018, "students"].isna().all()
    assert not (s["students"].fillna(-1) == 0).any()
    assert list(s["listed"]) == [True, False, False, False]


def test_cumulative_list_is_kept_apart_from_annual_counts():
    se = student_employment(
        EMPTY_CPT,
        _opt(
            [
                (2019, "cumulative", 6, "Acme", 5000, None, None),
                (2019, "year", 30, "Acme", 400, 250, 180),
            ]
        ),
    )
    assert se.opt_cumulative.students == 5000
    assert se.opt[2019].students == 400
    assert (se.opt[2019].opt, se.opt[2019].stem_opt) == (250, 180)
    assert annual_series(se, "opt")["students"].max() == 400


def test_cumulative_only_is_historical():
    se = student_employment(EMPTY_CPT, _opt([(2019, "cumulative", 6, "Acme", 5000, None, None)]))
    assert se.status == "Historical"
    assert se.latest("opt") is None
