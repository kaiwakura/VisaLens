import numpy as np
import pandas as pd

from visalens.features.build_features import (
    build_modelling_table,
    industry_as_of,
    lca_features,
    uscis_features,
    uscis_panel,
)


def test_panel_is_dense_with_zero_fill(small_hub):
    panel = uscis_panel(small_hub)
    assert len(panel) == 3 * len(range(2014, 2021))
    beta_2017 = panel.query("entity_id == 'BETA' and fiscal_year == 2017")
    assert beta_2017["initial_total"].item() == 0


def test_lags_streaks_and_labels(small_hub):
    f = uscis_features(uscis_panel(small_hub)).set_index(["entity_id", "origin_year"])
    acme = f.loc[("ACME", 2016)]
    assert acme["init_t"] == 7 and acme["init_t1"] == 6 and acme["init_t2"] == 5
    assert acme["init_streak"] == 3
    assert acme["label"] == 1
    beta = f.loc[("BETA", 2016)]
    assert beta["label"] == 0  # BETA's 2017 has no initial filings
    assert beta["init_denial_rate_3y"] == 3 / 9
    assert f.loc[("BETA", 2018), "years_since_last_initial"] == 2
    assert pd.isna(f.loc[("ACME", 2020), "label"])  # last year has no observable label


def test_no_future_information_in_features(small_hub):
    """Changing data after year t must not change features at t."""
    base = uscis_features(uscis_panel(small_hub)).set_index(["entity_id", "origin_year"])
    altered = small_hub.copy()
    future = altered["fiscal_year"] > 2016
    altered.loc[future, ["initial_approval", "new_employment_approval"]] *= 100
    changed = uscis_features(uscis_panel(altered)).set_index(["entity_id", "origin_year"])
    cols = [c for c in base.columns if c not in ("label", "next_initial_total")]
    early = base.index.get_level_values("origin_year") <= 2016
    pd.testing.assert_frame_equal(base.loc[early, cols], changed.loc[early, cols])


def test_first_seen_does_not_peek_ahead(small_hub):
    f = uscis_features(uscis_panel(small_hub)).set_index(["entity_id", "origin_year"])
    assert np.isnan(f.loc[("GAMMA", 2018), "years_since_first_seen"])
    assert f.loc[("GAMMA", 2019), "years_since_first_seen"] == 0


def test_eligibility_requires_recent_initial_activity(small_hub):
    table = build_modelling_table(small_hub, None, None)
    beta_years = set(table.loc[table["entity_id"] == "BETA", "origin_year"])
    assert beta_years == {2014, 2015, 2016, 2017, 2018}  # within 2 years of last filing
    assert "naics2" in table.columns


def test_industry_is_carried_forward_not_backward(small_hub):
    hub = small_hub.copy()
    hub.loc[(hub["entity_id"] == "ACME") & (hub["fiscal_year"] >= 2018), "naics2"] = "51"
    ind = industry_as_of(hub).set_index(["entity_id", "origin_year"])["naics2"]
    assert ind[("ACME", 2017)] == "54"
    assert ind[("ACME", 2019)] == "51"


def _lca_rows(entity, year, new_emp):
    return {
        "entity_id": entity,
        "fiscal_year": year,
        "case_number": f"{entity}-{year}",
        "visa_class": "H-1B",
        "case_status": "Certified",
        "soc_code": "15-1252",
        "pw_wage_level": "II",
        "decision_date": pd.Timestamp(f"{year}-03-01"),
        "workers_total": 1,
        "workers_new_employment": new_emp,
        "workers_change_employer": 0 if new_emp is not pd.NA else pd.NA,
        "workers_new_concurrent": 0 if new_emp is not pd.NA else pd.NA,
        "wage_annual": 100_000.0,
        "worksite_state": "WA",
        "h1b_dependent": False,
    }


def test_dol_features_are_missing_outside_file_coverage(small_hub):
    # LCA files cover 2016 (no worker-type breakdown) and 2017+ (with breakdown).
    lca = pd.DataFrame(
        [_lca_rows("ACME", 2016, pd.NA), _lca_rows("ACME", 2017, 1), _lca_rows("ACME", 2018, 1)]
    )
    for col in [
        "workers_total",
        "workers_new_employment",
        "workers_change_employer",
        "workers_new_concurrent",
    ]:
        lca[col] = lca[col].astype("Int16")
    t = build_modelling_table(small_hub, lca, None).set_index(["entity_id", "origin_year"])
    assert pd.isna(t.loc[("ACME", 2015), "lca_cases"])  # before the files start
    assert t.loc[("BETA", 2016), "lca_cases"] == 0  # covered year, no filings
    assert t.loc[("ACME", 2016), "lca_cases"] == 1
    assert pd.isna(t.loc[("ACME", 2016), "lca_new_hire_workers"])  # not published yet
    assert t.loc[("ACME", 2017), "lca_new_hire_workers"] == 1
    assert t.loc[("BETA", 2017), "lca_new_hire_workers"] == 0


def test_computer_share_counts_soc_2010_and_2018_codes():
    rows = [
        _lca_rows("ACME", 2019, 1) | {"soc_code": "15-1132", "case_number": "a"},  # SOC 2010
        _lca_rows("ACME", 2019, 1) | {"soc_code": "15-1252", "case_number": "b"},  # SOC 2018
        _lca_rows("ACME", 2019, 1) | {"soc_code": "13-2011", "case_number": "c"},  # accountant
        _lca_rows("ACME", 2019, 1) | {"soc_code": "15-2041", "case_number": "d"},  # statistician
    ]
    lca = pd.DataFrame(rows)
    for col in [
        "workers_total",
        "workers_new_employment",
        "workers_change_employer",
        "workers_new_concurrent",
    ]:
        lca[col] = lca[col].astype("Int16")
    f = lca_features(lca).set_index(["entity_id", "origin_year"])
    assert f.loc[("ACME", 2019), "lca_computer_share"] == 0.5
