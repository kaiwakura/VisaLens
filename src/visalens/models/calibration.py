"""Probability wrapper used by the deployed model.

Kept in its own module so pickled artifacts reference a stable import path.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.pipeline import Pipeline


class CalibratedModel:
    """A fitted pipeline followed by an isotonic map fitted on a *later* origin."""

    def __init__(self, model: Pipeline, calibrator: IsotonicRegression | None):
        self.model = model
        self.calibrator = calibrator

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        raw = self.model.predict_proba(X)[:, 1]
        p = self.calibrator.predict(raw) if self.calibrator is not None else raw
        return np.column_stack([1 - p, p])
