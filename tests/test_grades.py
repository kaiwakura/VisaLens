import math

import pandas as pd
import pytest

from visalens.analytics.grades import (
    StudentEvidence,
    career_grade,
    format_share,
    hiring_history,
    outlook_grade,
    plain_summary,
    student_evidence,
    year_ranges,
)

YEARS = (2024, 2025, 2026)


@pytest.mark.parametrize(
    ("p", "letter"),
    [(0.995, "A"), (0.85, "A"), (0.7, "B"), (0.49, "C"), (0.3, "D"), (0.1, "F")],
)
def test_outlook_bands(p, letter):
    assert outlook_grade(p).letter == letter


def test_a_coin_flip_forecast_is_not_described_negatively():
    grade = outlook_grade(0.49)
    assert grade.label == "Could go either way"
    assert "49%" in grade.detail


def test_unscored_employer_is_not_given_a_low_grade():
    assert outlook_grade(None).letter == "N/A"
    assert outlook_grade(math.nan).letter == "N/A"


def test_missing_student_data_is_not_evidence_against():
    history = hiring_history(StudentEvidence())
    assert history.level == "Not enough public information"
    assert all(i.status == "No public information" for i in history.indicators)
    assert not history.has_any


def test_old_ice_lists_count_as_historical_not_recent():
    history = hiring_history(StudentEvidence(cpt_years=(2017, 2018), cpt_latest=150))
    cpt = history.indicators[0]
    assert cpt.status == "Historical"
    assert history.level == "Older records only"
    assert cpt.years == "2017–2018"


def test_recent_evidence_in_two_sources():
    ev = StudentEvidence(
        cpt_years=(2019, 2024),
        cpt_latest=800,
        opt_years=(2024,),
        opt_latest=2000,
        f1_perm_cases=30,
        f1_perm_first=2016,
        f1_perm_last=2019,
    )
    history = hiring_history(ev)
    assert [i.status for i in history.indicators] == ["Recent", "Recent", "Historical"]
    assert history.level == "Recent record in several sources"


def test_cumulative_opt_list_alone_is_historical():
    history = hiring_history(StudentEvidence(opt_cumulative=True))
    assert history.indicators[1].status == "Historical"


def test_career_grade_needs_a_minimum_sample():
    assert career_grade({2026: 3}, total_cases=5, years=YEARS, volume_percentile=0.99).letter == (
        "N/A"
    )


def test_no_relevant_filings_with_enough_data_is_f():
    assert career_grade({}, total_cases=200, years=YEARS, volume_percentile=None).letter == "F"


def test_few_filings_cannot_earn_a_top_grade_from_a_high_share():
    # 6 of 12 filings is a 50% share, but the Wilson lower bound and low volume keep it down.
    grade = career_grade({2025: 3, 2026: 3}, total_cases=12, years=YEARS, volume_percentile=0.6)
    assert grade.letter in ("B", "C")


def test_size_alone_does_not_give_an_a():
    # Top-decile volume but a tiny share of a very large employer's filings.
    grade = career_grade(
        {2024: 30, 2025: 30, 2026: 26}, total_cases=17_000, years=YEARS, volume_percentile=0.97
    )
    assert grade.letter == "C"


def test_consistent_focused_recent_filer_gets_an_a():
    grade = career_grade(
        {2024: 25, 2025: 26, 2026: 26}, total_cases=412, years=YEARS, volume_percentile=0.95
    )
    assert grade.letter == "A"


def test_an_a_requires_a_filing_in_the_latest_year():
    grade = career_grade({2024: 60, 2025: 60}, total_cases=300, years=YEARS, volume_percentile=0.95)
    assert grade.letter != "A"


def test_summary_separates_h1b_activity_from_student_evidence():
    text = plain_summary(outlook_grade(0.99), hiring_history(StudentEvidence()))
    assert "little recent public data" in text
    text = plain_summary(
        outlook_grade(0.1), hiring_history(StudentEvidence(opt_years=(2024,), opt_latest=500))
    )
    assert "less certain" in text


def test_student_evidence_separates_years_and_cumulative_lists():
    cpt = pd.DataFrame({"calendar_year": [2018, 2024], "scope": "year", "cpt": [300, 800]})
    opt = pd.DataFrame(
        {
            "calendar_year": [2017, 2019],
            "scope": ["year", "cumulative"],
            "opt_or_stem_opt": [150, 4000],
        }
    )
    f1 = pd.Series({"f1_perm_cases": 12, "f1_perm_first": 2018, "f1_perm_last": 2021})
    ev = student_evidence(cpt, opt, f1)
    assert ev.cpt_years == (2018, 2024) and ev.cpt_latest == 800
    assert ev.opt_years == (2017,) and ev.opt_cumulative
    assert ev.f1_perm_last == 2021
    statuses = [i.status for i in hiring_history(ev).indicators]
    assert statuses == ["Recent", "Historical", "Historical"]


def test_student_evidence_with_no_rows():
    empty = pd.DataFrame(columns=["calendar_year", "scope", "cpt", "opt_or_stem_opt"])
    ev = student_evidence(empty, empty, None)
    assert ev == StudentEvidence()


def test_year_ranges_are_compact():
    assert year_ranges((2017, 2018, 2019, 2024)) == "2017–2019, 2024"
    assert year_ranges([2024]) == "2024"


def test_perm_evidence_is_described_as_sponsorship_not_green_cards():
    ev = StudentEvidence(f1_perm_cases=5, f1_perm_first=2016, f1_perm_last=2023)
    perm = hiring_history(ev).indicators[2]
    assert perm.status == "Recent" and perm.years == "FY2016–FY2023"
    assert "not finished green cards" in perm.text


def test_format_share_never_claims_certainty():
    assert format_share(0.998) == ">99%"
    assert format_share(0.004) == "<1%"
    assert format_share(0.0) == "0%"
    assert format_share(0.49) == "49%"


def test_cards_get_headline_numbers():
    out = outlook_grade(0.72)
    assert out.stat == "72%" and "next year" in out.note
    career = career_grade({2024: 30, 2025: 30, 2026: 40}, 400, (2024, 2025, 2026), 0.95)
    assert career.stat == "25%"
    assert career.extra.startswith("100 of 400 filings") and "3 of 3 years" in career.extra


def test_summary_for_middle_outlook_without_student_records():
    text = plain_summary(outlook_grade(0.5), hiring_history(StudentEvidence()))
    assert text.startswith("Still files some new H-1B petitions")
