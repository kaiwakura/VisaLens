import pandas as pd

from visalens.data.entity_matching import (
    MatchConfig,
    cluster_uscis_names,
    dol_reference,
    match_employers,
    uscis_reference,
)


def _hub(rows, fiscal_year=2020):
    df = pd.DataFrame(rows, columns=["employer_key", "tax_id", "state", "initial_approval"])
    for col in ("initial_denial", "continuing_approval", "continuing_denial"):
        df[col] = 0
    df["employer_name"] = df["employer_key"]
    df["fiscal_year"] = fiscal_year
    return df


def test_spelling_variants_with_same_tax_id_are_merged():
    hub = _hub(
        [
            ("COGNIZANT TECHNOLOGY SOLUTIONS US", "4155", "NJ", 100),
            ("COGNIZANT TECHNOLOGY SOLUTIONS US CORPORATIO", "4155", "NJ", 5),
        ]
    )
    clusters = cluster_uscis_names(hub)
    assert clusters["entity_id"].nunique() == 1
    assert set(clusters["entity_id"]) == {"COGNIZANT TECHNOLOGY SOLUTIONS US"}


def test_similar_names_with_different_tax_ids_are_not_merged():
    hub = _hub([("ACME SOFTWARE", "1111", "CA", 10), ("ACME SOFTWARES", "2222", "CA", 10)])
    assert cluster_uscis_names(hub)["entity_id"].nunique() == 2


def test_same_tax_id_but_different_names_are_not_merged():
    hub = _hub([("ALPHA ANALYTICS", "1111", "CA", 10), ("ZETA HEALTH", "1111", "CA", 10)])
    assert cluster_uscis_names(hub)["entity_id"].nunique() == 2


def test_typo_variant_sharing_a_minor_tax_id_is_merged():
    # The typo key's only suffix is a minor suffix of the main key, not its dominant one.
    hub = _hub(
        [
            ("MICROSOFT CORPORATION", "4442", "WA", 100),
            ("MICROSOFT CORPORATION", "4422", "WA", 1),
            ("MICROSOFT CORPORATIOIN", "4422", "WA", 1),
        ]
    )
    assert cluster_uscis_names(hub)["entity_id"].nunique() == 1


def test_shared_minor_tax_id_in_different_states_is_not_merged():
    hub = _hub(
        [
            ("MICROSOFT CORPORATION", "4442", "WA", 100),
            ("MICROSOFT CORPORATION", "4422", "WA", 1),
            ("MICROSOFT CORPORATIOIN", "4422", "TX", 1),
        ]
    )
    assert cluster_uscis_names(hub)["entity_id"].nunique() == 2


def _dol(rows):
    df = pd.DataFrame(
        rows, columns=["employer_key", "employer_fein_last4", "employer_state", "case_number"]
    )
    df["employer_name"] = df["employer_key"]
    return df


def _uscis_ref(rows):
    hub = _hub(rows)
    hub["entity_id"] = hub["employer_key"]
    return uscis_reference(hub)


def test_exact_match_and_taxid_conflict_flag():
    ref = _uscis_ref([("GOOGLE", "1234", "CA", 10)])
    dol = dol_reference(
        _dol(
            [
                ("GOOGLE", "1234", "CA", "a"),
            ]
        )
    )
    out = match_employers(dol, ref)
    assert out.loc[0, "match_type"] == "exact"
    dol2 = dol_reference(_dol([("GOOGLE", "9999", "CA", "b")]))
    assert match_employers(dol2, ref).loc[0, "match_type"] == "exact_taxid_conflict"


def test_fuzzy_match_requires_matching_fein_suffix():
    ref = _uscis_ref([("GLOBAL DATA SYSTEMS", "4321", "TX", 10)])
    corroborated = dol_reference(_dol([("GLOBAL DATA SYSTEM", "4321", "TX", "a")]))
    out = match_employers(corroborated, ref, MatchConfig(fuzzy_threshold=90))
    assert out.loc[0, "match_type"] == "fuzzy"
    assert out.loc[0, "entity_id"] == "GLOBAL DATA SYSTEMS"
    uncorroborated = dol_reference(_dol([("GLOBAL DATA SYSTEM", "0000", "TX", "a")]))
    out = match_employers(uncorroborated, ref, MatchConfig(fuzzy_threshold=90))
    assert out.loc[0, "match_type"] == "unmatched"
    assert out.loc[0, "entity_id"] == "GLOBAL DATA SYSTEM"


def test_fuzzy_match_requires_same_state():
    ref = _uscis_ref([("GLOBAL DATA SYSTEMS", "4321", "TX", 10)])
    dol = dol_reference(_dol([("GLOBAL DATA SYSTEM", "4321", "NY", "a")]))
    assert match_employers(dol, ref, MatchConfig(90)).loc[0, "match_type"] == "unmatched"


def test_full_name_joins_its_older_34_character_spelling():
    old = _hub([("ST JUDE MEDICAL CARDIOLOGY DIVISIO", "1234", "MN", 50)], fiscal_year=2019)
    new = _hub([("ST JUDE MEDICAL CARDIOLOGY DIVISION", "1234", "MN", 5)], fiscal_year=2023)
    new["employer_name"] = "ST JUDE MEDICAL CARDIOLOGY DIVISION INC"
    assert cluster_uscis_names(pd.concat([old, new]))["entity_id"].nunique() == 1
    other_tax = new.assign(tax_id="9999")
    assert cluster_uscis_names(pd.concat([old, other_tax]))["entity_id"].nunique() == 2


def test_long_dol_name_matches_cut_uscis_name_in_same_state():
    ref = _uscis_ref([("PRICEWATERHOUSECOOPERS ADVISORY SE", "8214", "FL", 10)])
    rows = [("PRICEWATERHOUSECOOPERS ADVISORY SERVICES", None, "FL", "a")]
    dol = _dol(rows).assign(employer_name="PricewaterhouseCoopers Advisory Services LLC")
    out = match_employers(dol_reference(dol), ref)
    assert out.loc[0, "match_type"] == "exact_truncated"
    assert out.loc[0, "entity_id"] == "PRICEWATERHOUSECOOPERS ADVISORY SE"
    elsewhere = dol.assign(employer_state="TX")
    assert match_employers(dol_reference(elsewhere), ref).loc[0, "match_type"] == "unmatched"
