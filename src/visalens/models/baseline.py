"""Non-ML baselines. Every model must beat these to justify its complexity."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin


class RuleBaseline(BaseEstimator, ClassifierMixin):
    """Predict continued activity from a single yes/no rule on the origin-year data.

    The rule's probability output is the empirical positive rate of each rule outcome on
    the training data, so ROC-AUC, Brier score and calibration can be compared with the
    ML models on equal terms. ``rule="filed_last_year"`` is the required baseline: the
    employer had any initial-employment decision in year t.
    """

    RULES: ClassVar[dict] = {
        "filed_last_year": lambda X: X["init_t"].to_numpy() > 0,
        "active_2_of_3_years": lambda X: X["init_active_years_3y"].to_numpy() >= 2,
    }

    def __init__(self, rule: str = "filed_last_year"):
        self.rule = rule

    def _flag(self, X: pd.DataFrame) -> np.ndarray:
        return self.RULES[self.rule](X)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> RuleBaseline:
        flag, y = self._flag(X), np.asarray(y)
        self.rate_true_ = float(y[flag].mean()) if flag.any() else 1.0
        self.rate_false_ = float(y[~flag].mean()) if (~flag).any() else 0.0
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = np.where(self._flag(X), self.rate_true_, self.rate_false_)
        return np.column_stack([1 - p, p])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._flag(X).astype(int)
