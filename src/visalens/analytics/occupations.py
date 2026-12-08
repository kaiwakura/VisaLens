"""Major -> occupation and job title -> occupation mapping.

Majors are CIP 2020 codes; occupations are SOC 2018 codes. The NCES CIP-SOC crosswalk
says which occupations a program *prepares students for*. It says nothing about which
majors a company actually hires, so VisaLens uses it only to select the occupations whose
filing history is relevant to a student's major.
"""

from __future__ import annotations

import re

import pandas as pd
from rapidfuzz import fuzz, process

_NON_ALNUM = re.compile(r"[^A-Z0-9 ]")


def normalize_title(title: str) -> str:
    return " ".join(_NON_ALNUM.sub(" ", str(title).upper()).split())


def major_options(cip_soc: pd.DataFrame) -> pd.DataFrame:
    """Distinct majors (6-digit CIP) that map to at least one occupation."""
    majors = cip_soc[["cip_code", "cip_title"]].drop_duplicates("cip_code")
    return majors.sort_values("cip_title").reset_index(drop=True)


def occupations_for_major(cip_soc: pd.DataFrame, cip_code: str) -> pd.DataFrame:
    return (
        cip_soc.loc[cip_soc["cip_code"] == cip_code, ["soc_code", "soc_title"]]
        .drop_duplicates("soc_code")
        .reset_index(drop=True)
    )


def title_lookup(
    onet_titles: pd.DataFrame, lca_titles: pd.DataFrame | None, soc_titles: pd.DataFrame | None
) -> pd.DataFrame:
    """O*NET titles plus titles employers wrote on LCAs, with a tie-break weight.

    O*NET titles are curated, so they get weight 1. An LCA title's weight is the share of
    that title's filings coded to the occupation.
    """
    cols = ["title", "title_norm", "soc_code", "soc_title", "weight"]
    onet = onet_titles.assign(weight=1.0)
    if lca_titles is None or lca_titles.empty:
        return onet[cols]
    lca = lca_titles.assign(title=lca_titles["title_norm"], weight=lca_titles["share"])
    if soc_titles is not None:
        lca = lca.merge(soc_titles, on="soc_code", how="left")
    return pd.concat([onet[cols], lca[cols]], ignore_index=True)


def match_job_title(
    query: str, titles: pd.DataFrame, limit: int = 5, min_score: float = 75.0
) -> pd.DataFrame:
    """Rank SOC occupations for a free-text job title (see ``title_lookup``).

    Each SOC keeps its best-scoring title, so "Software Development Engineer" and
    "Software Engineer" both resolve to 15-1252 Software Developers. Equal scores are
    broken by the title's weight.
    """
    q = normalize_title(query)
    if not q:
        return pd.DataFrame(columns=["soc_code", "soc_title", "matched_title", "score"])
    choices = titles["title_norm"].tolist()
    hits = process.extract(
        q, choices, scorer=fuzz.token_sort_ratio, limit=limit * 20, score_cutoff=min_score
    )
    rows = [
        {
            "soc_code": titles.iloc[i]["soc_code"],
            "soc_title": titles.iloc[i]["soc_title"],
            "matched_title": titles.iloc[i]["title"],
            "score": float(score),
            "weight": float(titles.iloc[i].get("weight", 1.0)),
        }
        for _, score, i in hits
    ]
    if not rows:
        return pd.DataFrame(columns=["soc_code", "soc_title", "matched_title", "score"])
    ranked = pd.DataFrame(rows).sort_values(["score", "weight"], ascending=False, kind="stable")
    return (
        ranked.drop_duplicates("soc_code").head(limit).drop(columns="weight").reset_index(drop=True)
    )


def is_stem_major(stem_cip: pd.DataFrame, cip_code: str) -> bool:
    return cip_code in set(stem_cip["cip_code"])
