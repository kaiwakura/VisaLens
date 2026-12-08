"""Employer-level CPT and OPT/STEM OPT records from ICE's top-200 employer lists.

ICE publishes annual top-200 lists for 2017, 2018, 2019 and 2024 (none for 2020-2023),
plus a cumulative 2003-2019 OPT list. Only the years an employer is listed carry a count:
a year it is not listed, and the unpublished years, are unknown, never zero. The
cumulative list is kept apart from the annual counts.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from visalens.analytics.grades import year_ranges

ICE_LIST_YEARS = (2017, 2018, 2019, 2024)
UNPUBLISHED_YEARS = "2020–2023"
RECENT_YEAR = 2024


@dataclass(frozen=True)
class ListYear:
    """One employer's entry in one annual ICE list (several ICE names are summed)."""

    year: int
    students: int
    rank: int  # best rank among the employer's ICE names that year
    opt: int | None = None  # OPT lists only: students on post-completion OPT
    stem_opt: int | None = None  # and on the STEM OPT extension (can overlap with opt)


@dataclass(frozen=True)
class Cumulative:
    students: int
    rank: int


@dataclass(frozen=True)
class StudentEmployment:
    cpt: dict[int, ListYear] = field(default_factory=dict)  # only years the employer is listed
    opt: dict[int, ListYear] = field(default_factory=dict)
    opt_cumulative: Cumulative | None = None
    ice_names: tuple[str, ...] = ()

    @property
    def listed(self) -> bool:
        return bool(self.cpt or self.opt or self.opt_cumulative)

    @property
    def status(self) -> str:
        """ "Recent" (on a 2024 list), "Historical" (older lists only) or "Not listed"."""
        if RECENT_YEAR in self.cpt or RECENT_YEAR in self.opt:
            return "Recent"
        return "Historical" if self.listed else "Not listed"

    def latest(self, program: str) -> ListYear | None:
        rows = self.cpt if program == "cpt" else self.opt
        return rows[max(rows)] if rows else None


def _int(value: object) -> int | None:
    return None if value is None or pd.isna(value) else int(value)


def _sum(values: pd.Series) -> int | None:
    """Sum of reported values; None when ICE reported none of them."""
    vals = values.dropna()
    return None if vals.empty else int(vals.sum())


def student_employment(cpt: pd.DataFrame, opt: pd.DataFrame) -> StudentEmployment:
    """Build one employer's record from its rows in the CPT and OPT lists.

    ICE sometimes lists the same company under two names in one year (for example
    "SAP" and "SAP America, Inc"). Each student has one employer name in SEVIS, so the
    rows are disjoint and their counts are summed.
    """

    def annual(df: pd.DataFrame, count: str) -> dict[int, ListYear]:
        rows = df.loc[df["scope"] == "year"] if not df.empty else df
        out = {}
        for year, g in rows.groupby("calendar_year"):
            out[int(year)] = ListYear(
                year=int(year),
                students=int(g[count].sum()),
                rank=int(g["rank"].min()),
                opt=_sum(g["opt"]) if "opt" in g else None,
                stem_opt=_sum(g["stem_opt"]) if "stem_opt" in g else None,
            )
        return dict(sorted(out.items()))

    cumulative = None
    if not opt.empty and (opt["scope"] == "cumulative").any():
        c = opt.loc[opt["scope"] == "cumulative"]
        cumulative = Cumulative(int(c["opt_or_stem_opt"].sum()), int(c["rank"].min()))
    names = sorted({*cpt.get("sevp_name", []), *opt.get("sevp_name", [])})
    return StudentEmployment(
        cpt=annual(cpt, "cpt"),
        opt=annual(opt, "opt_or_stem_opt"),
        opt_cumulative=cumulative,
        ice_names=tuple(names),
    )


def annual_series(se: StudentEmployment, program: str) -> pd.DataFrame:
    """One row per published ICE list year; ``students`` is NA when the employer is not listed.

    Columns: year, students, rank, opt, stem_opt, listed. The unpublished years 2020-2023
    are not rows at all, so nothing downstream can mistake them for zero.
    """
    rows = se.cpt if program == "cpt" else se.opt
    records = []
    for year in ICE_LIST_YEARS:
        r = rows.get(year)
        records.append(
            {
                "year": year,
                "students": r.students if r else pd.NA,
                "rank": r.rank if r else pd.NA,
                "opt": r.opt if r and r.opt is not None else pd.NA,
                "stem_opt": r.stem_opt if r and r.stem_opt is not None else pd.NA,
                "listed": r is not None,
            }
        )
    return pd.DataFrame.from_records(records).astype(
        {"students": "Int64", "rank": "Int64", "opt": "Int64", "stem_opt": "Int64"}
    )


def listed_years(se: StudentEmployment, program: str) -> str:
    """Listed years as compact ranges, e.g. "2017-2019, 2024" (with an en dash)."""
    return year_ranges(tuple(se.cpt if program == "cpt" else se.opt))
