from visalens.analytics.plain_language import GLOSSARY, PLAIN_FACTORS, plain_factor
from visalens.models.explain import FEATURE_TEXT


def test_every_model_feature_has_a_plain_label():
    assert set(FEATURE_TEXT) <= set(PLAIN_FACTORS)


def test_plain_factor_keeps_model_value():
    label, value = plain_factor(
        {
            "feature": "init_t",
            "text": "Initial-employment H-1B workers decided in the latest year: 1,751",
        }
    )
    assert label == "New H-1B hires and transfers last year" and value == "1,751"


def test_trend_shown_as_direction():
    f = {
        "feature": "init_trend_3y",
        "text": "3-year trend in initial-employment volume: -1.22 log pts/yr",
    }
    assert plain_factor(f)[1] == "falling"


def test_glossary_separates_filings_from_hires():
    assert "not a hire" in GLOSSARY["H-1B job filing (LCA)"]
    assert "not your" in GLOSSARY["Sponsorship forecast"]
