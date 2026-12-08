"""Classification and calibration metrics used to compare every model consistently."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class Metrics:
    n: int
    positive_rate: float
    threshold: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    pr_auc: float
    brier: float
    log_loss: float
    ece: float
    tn: int
    fp: int
    fn: int
    tp: int

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def reliability_table(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> list[dict[str, float]]:
    """Observed rate vs. mean predicted probability in equal-width probability bins."""
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    bins = np.minimum((y_prob * n_bins).astype(int), n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            rows.append(
                {
                    "bin_low": b / n_bins,
                    "bin_high": (b + 1) / n_bins,
                    "n": int(mask.sum()),
                    "mean_predicted": float(y_prob[mask].mean()),
                    "observed_rate": float(y_true[mask].mean()),
                }
            )
    return rows


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Bin-size-weighted mean |observed rate - mean predicted probability|."""
    rows = reliability_table(y_true, y_prob, n_bins)
    n = sum(r["n"] for r in rows)
    return float(sum(r["n"] / n * abs(r["observed_rate"] - r["mean_predicted"]) for r in rows))


def best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Threshold maximizing F1; chosen on validation data only, then frozen."""
    candidates = np.unique(np.round(y_prob, 3))
    if len(candidates) > 200:
        candidates = np.quantile(y_prob, np.linspace(0.01, 0.99, 199))
    scores = [f1_score(y_true, y_prob >= t, zero_division=0) for t in candidates]
    return float(candidates[int(np.argmax(scores))])


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Metrics:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1 - 1e-6)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    both_classes = len(np.unique(y_true)) == 2
    return Metrics(
        n=len(y_true),
        positive_rate=float(y_true.mean()),
        threshold=float(threshold),
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        roc_auc=float(roc_auc_score(y_true, y_prob)) if both_classes else float("nan"),
        pr_auc=float(average_precision_score(y_true, y_prob)) if both_classes else float("nan"),
        brier=float(brier_score_loss(y_true, y_prob)),
        log_loss=float(log_loss(y_true, y_prob, labels=[0, 1])),
        ece=expected_calibration_error(y_true, y_prob),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
    )


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric: str = "roc_auc",
    n_boot: int = 500,
    seed: int = 42,
) -> tuple[float, float]:
    """95% percentile bootstrap interval for a threshold-free metric."""
    fn = {"roc_auc": roc_auc_score, "pr_auc": average_precision_score, "brier": brier_score_loss}[
        metric
    ]
    rng = np.random.default_rng(seed)
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if metric != "brier" and len(np.unique(y_true[idx])) < 2:
            continue
        stats.append(fn(y_true[idx], y_prob[idx]))
    low, high = np.percentile(stats, [2.5, 97.5])
    return float(low), float(high)
