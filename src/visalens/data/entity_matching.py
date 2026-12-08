"""Link DOL (LCA, PERM) employers to USCIS H-1B Data Hub employers.

The agencies share no common identifier in the public files, so links are made at the
*employer* level only (never petition or person level):

1. ``exact``: identical normalized names, or (``exact_truncated``) identical after the
   34-character cut USCIS applied to petitioner names before FY2022, in the same state.
2. ``fuzzy``: names within the same blocking group (first token + state) whose
   token-sort similarity clears the threshold *and* that are corroborated by the last four
   digits of the employer tax ID (FEIN), which both agencies publish.
3. Anything else stays a separate, unlinked entity. A missed link only hides some DOL
   detail; a wrong link would attribute one company's filings to another, so the rules
   err towards not merging.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd
from rapidfuzz import fuzz, process

from visalens.data.employer_names import USCIS_NAME_LIMIT, truncated_key

log = logging.getLogger(__name__)

TRUNCATION_ENDS = 2022  # first USCIS fiscal year with untruncated petitioner names


class _UnionFind:
    def __init__(self, items):
        self.parent = {i: i for i in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def cluster_uscis_names(
    hub: pd.DataFrame, min_similarity: float = 90.0, shared_tax_similarity: float = 92.0
) -> pd.DataFrame:
    """Group spelling variants of one USCIS petitioner into a single entity.

    USCIS publishes "the most common spelling per tax ID" each year, so one company can
    appear as "COGNIZANT TECH SOLNS US" in one year and "COGNIZANT TECHNOLOGY SOLUTIONS
    US" in another. Left unmerged, the old spelling would look like an employer that
    stopped filing. Two keys are merged only if they share the same *dominant* tax-ID
    suffix, the same first token, and a token-set similarity >= ``min_similarity``.
    Typos also hit the tax-ID column itself (Microsoft appears under 15 suffixes), so a
    second, stricter rule merges keys that share *any* suffix and a state when the
    similarity is >= ``shared_tax_similarity``. A third rule joins full names from FY2022+
    to the 34-character names USCIS published before, when the cut name and tax ID agree.
    Returns employer_key -> entity_id, where entity_id is the cluster's largest key.
    """
    weight = (
        hub["initial_approval"]
        + hub["initial_denial"]
        + hub["continuing_approval"]
        + hub["continuing_denial"]
    )
    by_tax = (
        hub.assign(weight=weight)
        .dropna(subset=["tax_id"])
        .groupby(["employer_key", "tax_id"], observed=True)
        .agg(weight=("weight", "sum"), states=("state", lambda s: frozenset(s.dropna())))
        .reset_index()
        .sort_values("weight", ascending=False)
    )
    dominant = by_tax.drop_duplicates("employer_key")
    key_weight = weight.groupby(hub["employer_key"]).sum()
    uf = _UnionFind(key_weight.index)
    for _, group in dominant.groupby("tax_id"):
        keys = group["employer_key"].tolist()
        for i, a in enumerate(keys):
            for b in keys[i + 1 :]:
                if a.split()[0] == b.split()[0] and fuzz.token_set_ratio(a, b) >= min_similarity:
                    uf.union(a, b)
    by_tax["first_token"] = by_tax["employer_key"].str.split().str[0]
    for _, group in by_tax.groupby(["tax_id", "first_token"], observed=True):
        if len(group) < 2:
            continue
        rows = list(zip(group["employer_key"], group["states"], strict=True))
        for i, (a, states_a) in enumerate(rows):
            for b, states_b in rows[i + 1 :]:
                if states_a & states_b and fuzz.token_set_ratio(a, b) >= shared_tax_similarity:
                    uf.union(a, b)
    for long_key, short_key in _truncation_pairs(hub):
        uf.union(long_key, short_key)
    clusters = pd.DataFrame({"employer_key": key_weight.index})
    clusters["root"] = clusters["employer_key"].map(uf.find)
    clusters["weight"] = clusters["employer_key"].map(key_weight)
    canonical = (
        clusters.sort_values("weight", ascending=False)
        .drop_duplicates("root")
        .set_index("root")["employer_key"]
    )
    clusters["entity_id"] = clusters["root"].map(canonical)
    merged = (clusters["employer_key"] != clusters["entity_id"]).sum()
    log.info(
        "USCIS name clustering: %d keys -> %d entities (%d variants merged)",
        len(clusters),
        clusters["entity_id"].nunique(),
        merged,
    )
    return clusters[["employer_key", "entity_id"]]


def _truncation_pairs(hub: pd.DataFrame) -> set[tuple[str, str]]:
    """(full-name key, cut-name key) pairs that share a tax-ID suffix across the FY2022 change."""
    recent = hub.loc[
        hub["employer_name"].str.strip().str.len() > USCIS_NAME_LIMIT,
        ["employer_name", "employer_key", "tax_id"],
    ].drop_duplicates()
    recent = recent.assign(cut_key=recent["employer_name"].map(truncated_key))
    older = hub.loc[hub["fiscal_year"] < TRUNCATION_ENDS, ["employer_key", "tax_id"]]
    pairs = recent.merge(
        older.drop_duplicates(), left_on=["cut_key", "tax_id"], right_on=["employer_key", "tax_id"]
    )
    pairs = pairs.loc[pairs["employer_key_x"] != pairs["employer_key_y"]]
    return set(zip(pairs["employer_key_x"], pairs["employer_key_y"], strict=True))


@dataclass(frozen=True)
class MatchConfig:
    fuzzy_threshold: float = 94.0
    require_same_state: bool = True


def uscis_reference(hub: pd.DataFrame) -> pd.DataFrame:
    """One row per USCIS employer key with its entity, tax-ID suffixes and states."""
    ref = (
        hub.groupby(["employer_key", "entity_id"], observed=True)
        .agg(
            tax_ids=("tax_id", lambda s: frozenset(s.dropna())),
            states=("state", lambda s: frozenset(s.dropna())),
            first_year=("fiscal_year", "min"),
        )
        .reset_index()
    )
    ref["block"] = ref["employer_key"].str.split().str[0]
    ref["cut_name"] = ref["first_year"] < TRUNCATION_ENDS
    return ref


def _sets(df: pd.DataFrame, key: str, col: str) -> pd.Series:
    """Distinct non-missing values of ``col`` per ``key``, as frozensets."""
    pairs = df[[key, col]].dropna().astype(str).drop_duplicates()
    return pairs.groupby(key)[col].agg(frozenset)


def dol_reference(df: pd.DataFrame) -> pd.DataFrame:
    """One row per DOL employer key with its FEIN suffixes, states and a sample raw name."""
    keys = df["employer_key"].astype(str)
    df = df.assign(employer_key=keys)
    ref = (
        df.groupby("employer_key")
        .agg(n_cases=("case_number", "size"), raw_name=("employer_name", "first"))
        .reset_index()
    )
    empty = frozenset()
    for out, col in (("fein_last4", "employer_fein_last4"), ("states", "employer_state")):
        ref[out] = ref["employer_key"].map(_sets(df, "employer_key", col))
        ref[out] = ref[out].map(lambda v: v if isinstance(v, frozenset) else empty)
    ref["cut_key"] = ref["raw_name"].map(truncated_key)
    return ref


def match_employers(
    dol: pd.DataFrame, uscis: pd.DataFrame, config: MatchConfig | None = None
) -> pd.DataFrame:
    """Return a crosswalk: employer_key (DOL) -> entity_id, match_type, score."""
    config = config or MatchConfig()
    entity_of = dict(zip(uscis["employer_key"], uscis["entity_id"], strict=True))
    uscis_keys = set(entity_of)
    tax_ids = dict(zip(uscis["employer_key"], uscis["tax_ids"], strict=True))
    uscis_states = dict(zip(uscis["employer_key"], uscis["states"], strict=True))
    blocks = uscis.groupby("block")["employer_key"].apply(list).to_dict()

    rows = []
    cut_keys = set(uscis.loc[uscis["cut_name"], "employer_key"])
    columns = ["employer_key", "fein_last4", "states", "cut_key"]
    for key, feins, states, cut_key in dol[columns].itertuples(index=False):
        if key in uscis_keys:
            conflict = bool(feins and tax_ids[key] and not (feins & tax_ids[key]))
            rows.append(
                (key, entity_of[key], "exact_taxid_conflict" if conflict else "exact", 100.0)
            )
            continue
        # A long DOL name can only equal an older USCIS name after the same 34-character cut.
        if cut_key in cut_keys and uscis_states[cut_key] & states:
            rows.append((key, entity_of[cut_key], "exact_truncated", 100.0))
            continue
        candidates = blocks.get(key.split()[0], [])
        if config.require_same_state:
            candidates = [c for c in candidates if uscis_states[c] & states]
        best = (
            process.extractOne(
                key, candidates, scorer=fuzz.token_sort_ratio, score_cutoff=config.fuzzy_threshold
            )
            if candidates
            else None
        )
        if best and feins & tax_ids[best[0]]:
            rows.append((key, entity_of[best[0]], "fuzzy", float(best[1])))
        else:
            rows.append((key, key, "unmatched", float(best[1]) if best else 0.0))
    out = pd.DataFrame(rows, columns=["employer_key", "entity_id", "match_type", "score"])
    summary = out["match_type"].value_counts().to_dict()
    log.info("Employer matching: %s", summary)
    return out
