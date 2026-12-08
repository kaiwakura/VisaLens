import numpy as np
import pandas as pd
import pytest

from visalens.models.baseline import RuleBaseline
from visalens.models.evaluate import (
    best_f1_threshold,
    compute_metrics,
    expected_calibration_error,
)
from visalens.models.splits import (
    assert_no_temporal_overlap,
    expanding_window_folds,
)


def test_expanding_folds_train_only_on_earlier_origins():
    folds = expanding_window_folds(2016, [2021, 2022])
    assert folds[0].train_origins == (2016, 2017, 2018, 2019, 2020)
    assert folds[1].eval_origin == 2022
    df = pd.DataFrame({"origin_year": [2016, 2020, 2021, 2022]})
    train, evaluation = folds[0].masks(df)
    assert train.tolist() == [True, True, False, False]
    assert evaluation.tolist() == [False, False, True, False]


def test_fold_without_training_data_is_rejected():
    with pytest.raises(ValueError):
        expanding_window_folds(2020, [2020])


def test_leakage_guard():
    train = pd.DataFrame({"origin_year": [2019, 2020]})
    assert_no_temporal_overlap(train, pd.DataFrame({"origin_year": [2021]}))
    with pytest.raises(ValueError):
        assert_no_temporal_overlap(train, pd.DataFrame({"origin_year": [2020]}))


def test_metrics_on_perfect_and_constant_predictions():
    y = np.array([0, 0, 1, 1])
    perfect = compute_metrics(y, np.array([0.0, 0.1, 0.9, 1.0]))
    assert perfect.roc_auc == 1.0 and perfect.f1 == 1.0 and perfect.tp == 2
    constant = compute_metrics(y, np.full(4, 0.5))
    assert constant.roc_auc == 0.5
    assert constant.brier == pytest.approx(0.25)


def test_ece_is_zero_when_calibrated_within_bins():
    y = np.array([0, 1] * 50)
    assert expected_calibration_error(y, np.full(100, 0.5)) == pytest.approx(0.0)
    assert expected_calibration_error(y, np.full(100, 0.9)) == pytest.approx(0.4)


def test_best_threshold_separates_classes():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.7, 0.8])
    t = best_f1_threshold(y, p)
    assert 0.3 < t <= 0.7


def test_rule_baseline_probabilities_are_empirical_rates():
    X = pd.DataFrame({"init_t": [0, 0, 3, 5], "init_active_years_3y": [1, 1, 2, 3]})
    y = np.array([0, 1, 1, 1])
    model = RuleBaseline("filed_last_year").fit(X, y)
    assert model.predict(X).tolist() == [0, 0, 1, 1]
    np.testing.assert_allclose(model.predict_proba(X)[:, 1], [0.5, 0.5, 1.0, 1.0])
