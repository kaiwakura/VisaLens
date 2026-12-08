"""Dashboard grades: sponsorship outlook, international student hiring history and
career compatibility.

The three are kept separate on purpose. A company can sponsor many experienced H-1B
workers and leave little public trace of hiring students, or the reverse. Each function
takes precomputed facts for one employer, so the app only looks rows up.

None of these grades is anyone's chance of a job offer, sponsorship or visa.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

from visalens.analytics.company import wilson_interval

# ICE lists from this year on count as recent; older lists are historical evidence.
RECENT_ICE_YEAR = 2024
# PERM stopped recording the worker's visa status in FY2024, so "recent" means FY2022+.
RECENT_PERM_YEAR = 2022
MIN_LCAS_FOR_CAREER_GRADE = 10


@dataclass(frozen=True)
class Grade:
    letter: str  # A-F, or "N/A"
    label: str
    detail: str  # one full sentence for the details section
    stat: str = ""  # headline number for the card, e.g. "72%"
    note: str = ""  # short caption under that number
    extra: str = ""  # optional supporting numbers, e.g. "2,435 of 24,602 filings"


def format_share(p: float) -> str:
    """Percent that never claims certainty: 0.998 -> ">99%", 0.003 -> "<1%"."""
    if p > 0.99:
        return ">99%"
    if 0 < p < 0.01:
        return "<1%"
    return f"{p:.0%}"


def outlook_grade(probability: float | None, history: str | None = None) -> Grade:
    """Letter grade for the calibrated forecast of next-year initial H-1B filings."""
    if probability is None or (isinstance(probability, float) and math.isnan(probability)):
        return Grade(
            "N/A",
            "Not scored",
            "No initial H-1B petitions in the last three fiscal years, so the model does "
            "not score this employer.",
            "—",
            "No new H-1B petitions in the last 3 years, so there is no forecast.",
        )
    bands = [
        (0.85, "A", "Very likely to keep filing"),
        (0.65, "B", "Likely to keep filing"),
        (0.40, "C", "Could go either way"),
        (0.15, "D", "Less likely to keep filing"),
        (0.00, "F", "Unlikely to keep filing"),
    ]
    letter, label = next((g, lbl) for cut, g, lbl in bands if probability >= cut)
    shown = "<1%" if probability < 0.01 else format_share(probability)
    suffix = f" ({history})" if history else ""
    return Grade(
        letter,
        label,
        f"{shown} chance of filing new H-1B petitions next year{suffix}.",
        shown,
        "chance it files for at least one new H-1B worker next year",
    )


@dataclass(frozen=True)
class StudentEvidence:
    """Employer-level public evidence of international student employment.

    ``*_years`` hold the ICE list years the employer appears in; counts are for the most
    recent of those years. PERM counts are cases for degree holders on F-1 status.
    """

    cpt_years: tuple[int, ...] = ()
    cpt_latest: int | None = None
    opt_years: tuple[int, ...] = ()
    opt_latest: int | None = None
    opt_cumulative: bool = False  # on ICE's cumulative 2003-2019 OPT list
    f1_perm_cases: int = 0
    f1_perm_first: int | None = None
    f1_perm_last: int | None = None


@dataclass(frozen=True)
class Indicator:
    name: str
    status: str  # "Recent", "Historical" or "No public information"
    years: str  # reporting years behind the status, e.g. "2017-2019, 2024" (en dash in output)
    value: str  # the number shown on the card
    text: str  # one plain sentence for the details section


@dataclass(frozen=True)
class HiringHistory:
    level: str  # descriptive, never a letter: the data cannot support a full scale
    indicators: list[Indicator] = field(default_factory=list)

    @property
    def has_recent(self) -> bool:
        return any(i.status == "Recent" for i in self.indicators)

    @property
    def has_any(self) -> bool:
        return any(i.status != "No public information" for i in self.indicators)


def year_ranges(years: tuple[int, ...] | list[int]) -> str:
    """Compact year list: (2017, 2018, 2019, 2024) -> "2017-2019, 2024" (with an en dash)."""
    runs: list[list[int]] = []
    for y in sorted(set(years)):
        if runs and y == runs[-1][-1] + 1:
            runs[-1].append(y)
        else:
            runs.append([y])
    return ", ".join(f"{r[0]}–{r[-1]}" if len(r) > 1 else str(r[0]) for r in runs)


def student_evidence(
    cpt: pd.DataFrame, opt: pd.DataFrame, perm_f1: pd.Series | None
) -> StudentEvidence:
    """Collect one employer's ICE list rows and PERM F-1 counts into ``StudentEvidence``."""

    def by_year(df: pd.DataFrame, col: str) -> tuple[tuple[int, ...], int | None]:
        rows = df.loc[df["scope"] == "year"] if not df.empty else df
        if rows.empty:
            return (), None
        latest = rows.loc[rows["calendar_year"].idxmax(), col]
        years = tuple(sorted({int(y) for y in rows["calendar_year"]}))
        return years, None if pd.isna(latest) else int(latest)

    def year(value: object) -> int | None:
        return None if value is None or pd.isna(value) else int(value)

    cpt_years, cpt_latest = by_year(cpt, "cpt")
    opt_years, opt_latest = by_year(opt, "opt_or_stem_opt")
    cumulative = not opt.empty and bool((opt["scope"] == "cumulative").any())
    f1 = perm_f1 if perm_f1 is not None else pd.Series(dtype=float)
    return StudentEvidence(
        cpt_years=cpt_years,
        cpt_latest=cpt_latest,
        opt_years=opt_years,
        opt_latest=opt_latest,
        opt_cumulative=cumulative,
        f1_perm_cases=int(f1.get("f1_perm_cases", 0) or 0),
        f1_perm_first=year(f1.get("f1_perm_first")),
        f1_perm_last=year(f1.get("f1_perm_last")),
    )


def _ice_indicator(
    name: str, program: str, years: tuple[int, ...], latest: int | None, cumulative: bool
) -> Indicator:
    if not years and not cumulative:
        return Indicator(
            name,
            "No public information",
            "",
            "Not on ICE's top-200 list",
            f"ICE only names its top 200 {program} employers each year, so most companies "
            "never appear. This is not evidence that the company doesn't hire students.",
        )
    recent = bool(years) and max(years) >= RECENT_ICE_YEAR
    shown = ([year_ranges(years)] if years else []) + (["2003–2019 total"] if cumulative else [])
    value = (
        f"{latest:,} students in {max(years)}"
        if years and latest
        else "On the 2003–2019 list"
        if not years
        else f"Listed in {max(years)}"
    )
    text = f"On ICE's top-200 list of {program} employers in {', '.join(shown)}." + (
        f" {latest:,} students in {max(years)}." if years and latest else ""
    )
    return Indicator(name, "Recent" if recent else "Historical", ", ".join(shown), value, text)


def hiring_history(ev: StudentEvidence) -> HiringHistory:
    """Separate indicators plus a descriptive level. Missing data never counts against."""
    indicators = [
        _ice_indicator("Internships (CPT)", "CPT", ev.cpt_years, ev.cpt_latest, False),
        _ice_indicator(
            "OPT and STEM OPT", "OPT and STEM OPT", ev.opt_years, ev.opt_latest, ev.opt_cumulative
        ),
    ]
    name = "Green card sponsorship records"
    if ev.f1_perm_cases > 0 and ev.f1_perm_last is not None:
        recent = ev.f1_perm_last >= RECENT_PERM_YEAR
        first = ev.f1_perm_first or ev.f1_perm_last
        years = f"FY{first}" if first == ev.f1_perm_last else f"FY{first}–FY{ev.f1_perm_last}"
        indicators.append(
            Indicator(
                name,
                "Recent" if recent else "Historical",
                years,
                f"{ev.f1_perm_cases:,} for F-1 graduates",
                f"{ev.f1_perm_cases:,} green card applications (PERM) for workers with a degree "
                f"who were on an F-1 student visa when filed, {years}. These are sponsorship "
                "filings, not finished green cards, and not a share of students hired.",
            )
        )
    else:
        indicators.append(
            Indicator(
                name,
                "No public information",
                "",
                "None found for F-1 graduates",
                "No green card applications (PERM) for workers on an F-1 visa in FY2015–FY2024. "
                "Many graduates switch to H-1B first, so this is not evidence against.",
            )
        )
    recent = sum(i.status == "Recent" for i in indicators)
    if recent >= 2:
        level = "Recent record in several sources"
    elif recent == 1:
        level = "Recent record in one source"
    elif any(i.status == "Historical" for i in indicators):
        level = "Older records only"
    else:
        level = "Not enough public information"
    return HiringHistory(level, indicators)


def career_grade(
    relevant_by_year: dict[int, int],
    total_cases: int,
    years: tuple[int, ...],
    volume_percentile: float | None,
) -> Grade:
    """Grade an employer's recent LCA filings for the user's occupations.

    Focus counts most: the lower 95% Wilson bound of the share of its filings in these
    occupations, so a handful of filings cannot earn a high share. Volume is a percentile
    among employers filing for the same occupations, which fits rare and common jobs alike
    and stops rewarding size past the top decile. Consistency rewards filings in every
    year, and an A needs a filing in the latest year and at least 10 relevant filings.
    """
    if total_cases < MIN_LCAS_FOR_CAREER_GRADE:
        return Grade(
            "N/A",
            "Too few filings to grade",
            f"Only {total_cases} H-1B job filings in FY{years[0]}–FY{years[-1]}; "
            f"at least {MIN_LCAS_FOR_CAREER_GRADE} are needed.",
            "—",
            f"Only {total_cases} H-1B job filings in FY{years[0]}–FY{years[-1]}, "
            f"fewer than the {MIN_LCAS_FOR_CAREER_GRADE} needed to grade",
        )
    relevant = sum(relevant_by_year.get(y, 0) for y in years)
    share = relevant / total_cases
    period = f"FY{years[0]}–FY{years[-1]}"
    if relevant == 0:
        return Grade(
            "F",
            "No recent filings in your field",
            f"None of its {total_cases:,} H-1B job filings in {period} were in your field.",
            "0%",
            "of its H-1B job filings were in your field",
            f"0 of {total_cases:,} filings, {period}",
        )
    share_low = wilson_interval(relevant, total_cases)[0]
    focus = (
        3.0
        if share_low >= 0.25
        else 2.0
        if share_low >= 0.10
        else 1.0
        if share_low >= 0.03
        else 0.5
    )
    pct = volume_percentile or 0.0
    volume = 2.0 if pct >= 0.9 else 1.0 if pct >= 0.6 else 0.5
    active = sum(relevant_by_year.get(y, 0) > 0 for y in years)
    consistency = 1.0 if active == len(years) else 0.5 if active >= 2 else 0.0
    score = focus + volume + consistency
    recent = relevant_by_year.get(years[-1], 0) > 0
    if score >= 5 and recent and relevant >= 10:
        letter, label = "A", "Strong match"
    elif score >= 4:
        letter, label = "B", "Good match"
    elif score >= 3:
        letter, label = "C", "Some match"
    else:
        letter, label = "D", "Weak match"
    detail = (
        f"{relevant:,} of its {total_cases:,} H-1B job filings ({format_share(share)}) in "
        f"{period} were in your field, with filings in {active} of {len(years)} years."
    )
    extra = (
        f"{relevant:,} of {total_cases:,} filings, {period} · "
        f"filed in {active} of {len(years)} years"
    )
    return Grade(
        letter,
        label,
        detail,
        format_share(share),
        "of its H-1B job filings were in your field",
        extra,
    )


def plain_summary(outlook: Grade, history: HiringHistory) -> str:
    """One or two plain sentences that read the two employer-level results together."""
    strong = outlook.letter in ("A", "B")
    weak = outlook.letter in ("D", "F", "N/A")
    if strong and history.has_recent:
        return (
            "Sponsors H-1B visas regularly and has recent records of employing international "
            "students."
        )
    if strong:
        return (
            "Sponsors H-1B visas regularly, but there is little recent public data on whether "
            "it hires international students. H-1B numbers alone don't show whether those "
            "hires were students or experienced workers."
        )
    if weak and history.has_recent:
        return (
            "Has recently employed international students, but files few new H-1B petitions, "
            "so long-term visa sponsorship is less certain."
        )
    if outlook.letter == "C" and not history.has_any:
        return (
            "Still files some new H-1B petitions, but public data says little about whether "
            "it hires international students."
        )
    if history.has_any:
        return (
            "Has some records of employing international students, and its H-1B outlook is "
            "uncertain."
        )
    return "Public data says little about this company's visa sponsorship or student hiring."
