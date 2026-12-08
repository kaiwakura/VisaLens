"""Batch inference: score every eligible employer at the latest origin year.

The deployed app never trains or scores models. It reads the table written here, which
holds one calibrated probability and its top contributing factors per employer.
"""

from __future__ import annotations

import json
import logging

import joblib
import numpy as np
import pandas as pd

from visalens.config import get_paths, load_config, setup_logging
from visalens.models.explain import attributions, global_importance, top_factors
from visalens.models.train import prepare_frame

log = logging.getLogger(__name__)


def confidence_label(row: pd.Series) -> str:
    """Coarse reliability flag shown next to each prediction."""
    if row["init_active_years_all"] <= 1:
        return "limited history"
    if row["init_active_years_all"] >= 4 and row["init_mean_3y"] >= 3:
        return "established history"
    return "moderate history"


def score_latest(table: pd.DataFrame, bundle: dict) -> tuple[pd.DataFrame, pd.Series]:
    origin = int(table["origin_year"].max())
    latest = prepare_frame(table.loc[table["origin_year"] == origin]).set_index("entity_id")
    features = bundle["features"]
    model = bundle["model"]
    prob = model.predict_proba(latest[features])[:, 1]
    contrib = attributions(model.model, latest[features], features)
    out = pd.DataFrame(
        {
            "entity_id": latest.index,
            "origin_year": origin,
            "target_year": origin + 1,
            "probability": np.round(prob, 4),
            "confidence": latest.apply(confidence_label, axis=1).to_numpy(),
            "factors_json": [
                json.dumps(top_factors(contrib.loc[e], latest.loc[e, features]))
                for e in latest.index
            ],
        }
    )
    return out, global_importance(contrib)


def main() -> None:
    paths = get_paths()
    cfg = load_config()
    bundle = joblib.load(paths.artifacts / "model.joblib")
    table = pd.read_parquet(paths.processed / "modelling_table.parquet")
    table = table.loc[table["origin_year"] >= cfg["model"]["first_origin"]]
    predictions, importance = score_latest(table, bundle)
    paths.processed.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(paths.processed / "predictions.parquet", index=False)
    importance.rename("mean_abs_shap").to_csv(
        paths.artifacts / "global_importance.csv", index_label="feature"
    )
    log.info(
        "Scored %d employers for FY%d (mean probability %.3f)",
        len(predictions),
        predictions["target_year"].iloc[0],
        predictions["probability"].mean(),
    )


if __name__ == "__main__":
    setup_logging()
    main()
