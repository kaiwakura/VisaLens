"""Chronological train/validation/test splits over prediction origin years.

Every row in the modelling table is (employer, origin year t): features use data from
fiscal years <= t and the label comes from t + 1. A model evaluated on origin v may only
be trained on origins whose labels were observable before v's features were built, i.e.
origins <= v - 1 (their labels are from <= v). Using origin v - 1 is safe because its
label year (v) is the same year as the validation features, not a later one.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

ORIGIN_COL = "origin_year"


@dataclass(frozen=True)
class Fold:
    name: str
    train_origins: tuple[int, ...]
    eval_origin: int

    def masks(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        origins = df[ORIGIN_COL].to_numpy()
        return np.isin(origins, self.train_origins), origins == self.eval_origin


def expanding_window_folds(first_origin: int, eval_origins: Sequence[int]) -> list[Fold]:
    """One fold per evaluation origin, training on every earlier origin."""
    folds = []
    for v in eval_origins:
        if v <= first_origin:
            raise ValueError(f"Evaluation origin {v} leaves no training data")
        folds.append(Fold(f"eval_{v}", tuple(range(first_origin, v)), v))
    return folds


def assert_no_temporal_overlap(train: pd.DataFrame, evaluation: pd.DataFrame) -> None:
    """Guard used in training code and tests: training labels must precede evaluation."""
    if train.empty or evaluation.empty:
        return
    latest_train_label = train[ORIGIN_COL].max() + 1
    eval_feature_year = evaluation[ORIGIN_COL].min()
    if latest_train_label > eval_feature_year:
        raise ValueError(
            f"Leakage: training labels reach FY{latest_train_label} but evaluation features "
            f"end at FY{eval_feature_year}"
        )
