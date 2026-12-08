import math

import pandas as pd
import pytest

from visalens.analytics.build_app_data import perm_f1_cases, sevp_entity_map
from visalens.analytics.company import (
    approval_rate,
    distribution,
    sponsorship_metrics,
    uscis_yearly,
    wilson_interval,
)
from visalens.analytics.occupations import match_job_title, normalize_title, title_lookup


def test_approval_rate_uses_decisions_as_denominator():
    assert approval_rate(90, 10) == 0.9
    assert math.isnan(approval_rate(0, 0))


def test_wilson_interval_contains_estimate_and_stays_in_bounds():
    low, high = wilson_interval(10, 10)
    assert 0.6 < low < 1.0 and high == pytest.approx(1.0)
    assert all(math.isnan(x) for x in wilson_interval(0, 0))


def _rows():
    return pd.DataFrame(
        {
            "fiscal_year": [2023, 2023, 2025],
            "initial_approval": [10, 5, 30],
            "initial_denial": [1, 0, 0],
            "continuing_approval": [3, 0, 4],
            "continuing_denial": [0, 0, 1],
        }
    )


def test_uscis_yearly_fills_gaps_and_computes_yoy():
    y = uscis_yearly(_rows(), range(2023, 2026)).set_index("fiscal_year")
    assert y.loc[2023, "initial_approval"] == 15
    assert y.loc[2024, "initial_decisions"] == 0
    assert pd.isna(y.loc[2024, "initial_approval_rate"])
    assert pd.isna(y.loc[2025, "initial_approval_yoy"])  # prior year was zero
    assert y.loc[2025, "continuing_approval_rate"] == 0.8


def test_sponsorship_metrics_never_invent_unavailable_values():
    metrics = {m.name: m for m in sponsorship_metrics(uscis_yearly(_rows(), range(2023, 2026)))}
    assert metrics["Sponsorship volume"].value == 45
    assert metrics["Initial petition approval rate"].value == pytest.approx(45 / 46)
    assert not metrics["Share of new hires sponsored"].available
    assert metrics["Share of new hires sponsored"].value is None
    assert not metrics["Sponsorship intensity"].available


def test_sponsorship_intensity_is_labelled_proxy_with_employee_count():
    metrics = {
        m.name: m
        for m in sponsorship_metrics(uscis_yearly(_rows(), range(2023, 2026)), employee_count=1500)
    }
    proxy = metrics["Sponsorship intensity (proxy)"]
    assert proxy.value == pytest.approx(45 / 3 / 1500 * 1000)
    assert "Proxy" in proxy.note


def test_distribution_shares_sum_to_one():
    df = pd.DataFrame({"state": ["WA", "CA", "WA"], "cases": [2, 1, 1]})
    out = distribution(df, "state", "cases")
    assert out.iloc[0]["state"] == "WA" and out["share"].sum() == pytest.approx(1.0)


def test_job_title_matching_standardizes_variants():
    titles = pd.DataFrame(
        {
            "title": ["Software Developer", "Software Engineer", "Data Scientist"],
            "soc_code": ["15-1252", "15-1252", "15-2051"],
            "soc_title": ["Software Developers", "Software Developers", "Data Scientists"],
        }
    )
    titles["title_norm"] = titles["title"].map(normalize_title)
    for query in ["software engineer", "Software Developer", "SOFTWARE ENGINEER!"]:
        assert match_job_title(query, titles).iloc[0]["soc_code"] == "15-1252"
    assert match_job_title("", titles).empty


def test_sevp_brand_names_match_prefix_but_skip_small_homonyms():
    entities = pd.DataFrame(
        {
            "entity_id": [
                "AMAZON COM SERVICES",
                "AMAZON WEB SERVICES",
                "AMAZONIA FOODS",
                "META PLATFORMS",
                "META SYSTEMS",
            ],
            "activity": [1000, 500, 900, 800, 3],
        }
    )
    out = sevp_entity_map(pd.Series(["Amazon", "Meta"]), entities)
    assert set(out.loc[out["sevp_name"] == "Amazon", "entity_id"]) == {
        "AMAZON COM SERVICES",
        "AMAZON WEB SERVICES",
    }
    assert set(out.loc[out["sevp_name"] == "Meta", "entity_id"]) == {"META PLATFORMS"}


def test_job_title_ties_go_to_the_occupation_employers_use_most():
    onet = pd.DataFrame(
        {
            "title": ["Economists"],
            "title_norm": ["ECONOMISTS"],
            "soc_code": ["19-3011"],
            "soc_title": ["Economists"],
        }
    )
    # Employers file "ECONOMIST" mostly as 19-3011, sometimes as financial analysts.
    lca = pd.DataFrame(
        {
            "title_norm": ["ECONOMIST", "ECONOMIST"],
            "soc_code": ["13-2051", "19-3011"],
            "cases": [20, 180],
            "share": [0.1, 0.9],
        }
    )
    socs = pd.DataFrame(
        {"soc_code": ["13-2051", "19-3011"], "soc_title": ["Financial Analysts", "Economists"]}
    )
    hits = match_job_title("economist", title_lookup(onet, lca, socs))
    assert hits.iloc[0]["soc_code"] == "19-3011"


def test_perm_f1_counts_only_degree_holders_on_f1():
    perm = pd.DataFrame(
        {
            "entity_id": ["A", "A", "A", "A", "B"],
            "fiscal_year": [2019, 2023, 2023, 2023, 2020],
            "class_of_admission": ["F-1", "F-1", "H-1B", "F-1", "H-1B"],
            "worker_education": ["Master's", "Bachelor's", "Master's", "None", "Master's"],
        }
    )
    out = perm_f1_cases(perm).set_index("entity_id")
    assert list(out.index) == ["A"]
    assert out.loc["A"].tolist() == [2, 2019, 2023]
