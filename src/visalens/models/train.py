"""Model selection, temporal evaluation and final training.

Run with ``python -m visalens.models.train``. Steps:

1. Hyperparameter selection for each model family with expanding-window folds
   (validation origins from config). The test origins are never touched here.
2. Probability calibration check (isotonic, fitted on a later origin than the model).
3. Rolling-origin test: for each test origin T, refit the chosen configuration on all
   origins < T and score T once.
4. Fit the deployment model on every labelled origin and save artifacts.
"""

from __future__ import annotations

import copy
import itertools
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from visalens.config import get_paths, load_config, setup_logging
from visalens.models.baseline import RuleBaseline
from visalens.models.calibration import CalibratedModel
from visalens.models.evaluate import (
    best_f1_threshold,
    bootstrap_ci,
    compute_metrics,
    reliability_table,
)
from visalens.models.splits import assert_no_temporal_overlap, expanding_window_folds

log = logging.getLogger(__name__)

# Count-like features are heavy-tailed (a few employers file thousands of petitions),
# so linear models see log1p(x). Tree models are invariant to monotone transforms.
COUNT_FEATURES = [
    "init_t",
    "init_t1",
    "init_t2",
    "init_mean_3y",
    "cont_t",
    "cont_mean_3y",
    "lca_cases",
    "lca_workers",
    "lca_new_hire_workers",
    "lca_q4_cases",
    "lca_distinct_soc",
    "lca_worksite_states",
    "perm_cases",
    "perm_certified",
]
RATIO_FEATURES = [
    "init_change_1y",
    "init_trend_3y",
    "init_active_years_3y",
    "init_active_years_all",
    "init_active_share_all",
    "init_streak",
    "years_since_first_seen",
    "years_since_last_initial",
    "init_denial_rate_3y",
    "cont_denial_rate_3y",
    "new_employment_share_3y",
    "change_employer_share_3y",
    "init_to_cont_ratio_3y",
    "lca_certified_share",
    "lca_withdrawn_share",
    "lca_computer_share",
    "lca_level_1_2_share",
    "lca_h1b_dependent",
]
WAGE_FEATURES = ["lca_median_wage"]
CATEGORICAL_FEATURES = ["naics2"]

FEATURE_GROUPS = {
    "uscis_history": [
        f for f in COUNT_FEATURES + RATIO_FEATURES if not f.startswith(("lca_", "perm_"))
    ],
    "lca": [f for f in COUNT_FEATURES + RATIO_FEATURES + WAGE_FEATURES if f.startswith("lca_")],
    "perm": [f for f in COUNT_FEATURES if f.startswith("perm_")],
    "industry": CATEGORICAL_FEATURES,
}


def prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Convert pandas nullable dtypes to the float/object + NaN that sklearn expects."""
    out = df.copy()
    for col in out.columns:
        if col in CATEGORICAL_FEATURES:
            out[col] = out[col].astype(object).where(out[col].notna(), np.nan)
        elif col.startswith(("init_", "cont_", "lca_", "perm_", "new_", "change_", "years_")):
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    return out


def make_preprocessor(features: list[str], scale: bool) -> ColumnTransformer:
    """Imputation and encoding, fitted on training rows only inside each Pipeline."""
    counts = [f for f in features if f in COUNT_FEATURES]
    wages = [f for f in features if f in WAGE_FEATURES]
    others = [f for f in features if f in RATIO_FEATURES]
    cats = [f for f in features if f in CATEGORICAL_FEATURES]

    def numeric(log_transform: bool) -> Pipeline:
        steps: list[tuple[str, Any]] = []
        if log_transform:
            steps.append(("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")))
        steps.append(("impute", SimpleImputer(strategy="median", add_indicator=True)))
        if scale:
            steps.append(("scale", StandardScaler()))
        return Pipeline(steps)

    transformers = []
    if counts:
        transformers.append(("counts", numeric(log_transform=scale), counts))
    if wages:
        transformers.append(("wages", numeric(log_transform=scale), wages))
    if others:
        transformers.append(("ratios", numeric(log_transform=False), others))
    if cats:
        transformers.append(
            (
                "industry",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore", min_frequency=200, sparse_output=False
                            ),
                        ),
                    ]
                ),
                cats,
            )
        )
    return ColumnTransformer(transformers, verbose_feature_names_out=True)


@dataclass
class ModelSpec:
    name: str
    grid: dict[str, list[Any]]
    build: Any  # callable(params, features, seed) -> estimator
    results: list[dict[str, Any]] = field(default_factory=list)


def _logreg(params: dict[str, Any], features: list[str], seed: int) -> Pipeline:
    return Pipeline(
        [
            ("prep", make_preprocessor(features, scale=True)),
            ("model", LogisticRegression(C=params["C"], max_iter=2000, random_state=seed)),
        ]
    )


def _forest(params: dict[str, Any], features: list[str], seed: int) -> Pipeline:
    return Pipeline(
        [
            ("prep", make_preprocessor(features, scale=False)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=params["n_estimators"],
                    max_depth=params["max_depth"],
                    min_samples_leaf=params["min_samples_leaf"],
                    max_features="sqrt",
                    n_jobs=-1,
                    random_state=seed,
                ),
            ),
        ]
    )


def _xgb(params: dict[str, Any], features: list[str], seed: int) -> Pipeline:
    return Pipeline(
        [
            ("prep", make_preprocessor(features, scale=False)),
            (
                "model",
                XGBClassifier(
                    n_estimators=params["n_estimators"],
                    max_depth=params["max_depth"],
                    learning_rate=params["learning_rate"],
                    min_child_weight=params["min_child_weight"],
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=1.0,
                    tree_method="hist",
                    eval_metric="logloss",
                    n_jobs=-1,
                    random_state=seed,
                ),
            ),
        ]
    )


def model_specs() -> list[ModelSpec]:
    return [
        ModelSpec("logistic_regression", {"C": [0.01, 0.1, 1.0]}, _logreg),
        ModelSpec(
            "random_forest",
            {"n_estimators": [200], "max_depth": [10, 16], "min_samples_leaf": [20, 100]},
            _forest,
        ),
        ModelSpec(
            "xgboost",
            {
                "n_estimators": [200, 500],
                "max_depth": [3, 5],
                "learning_rate": [0.05],
                "min_child_weight": [1, 10],
            },
            _xgb,
        ),
    ]


def _grid(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    keys = list(grid)
    return [dict(zip(keys, values, strict=True)) for values in itertools.product(*grid.values())]


def _xy(df: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    return df[features], df["label"].astype(int).to_numpy()


def _cross_validate(table: pd.DataFrame, cfg: dict[str, Any], fit_predict) -> list[Any]:
    """Metrics per expanding-window fold; ``fit_predict(train, valid)`` returns P(label=1)."""
    folds = expanding_window_folds(
        cfg["model"]["first_origin"], cfg["model"]["cv_validation_origins"]
    )
    scores = []
    for fold in folds:
        train_mask, eval_mask = fold.masks(table)
        train, valid = table.loc[train_mask], table.loc[eval_mask]
        assert_no_temporal_overlap(train, valid)
        scores.append(compute_metrics(valid["label"].astype(int), fit_predict(train, valid)))
    return scores


def _mean_scores(scores: list[Any]) -> dict[str, float]:
    return {
        m: float(np.mean([getattr(s, m) for s in scores]))
        for m in ("pr_auc", "roc_auc", "log_loss", "brier")
    }


def _fit_predict(build, params, features, seed):
    def run(train: pd.DataFrame, valid: pd.DataFrame) -> np.ndarray:
        model = build(params, features, seed).fit(*_xy(train, features))
        return model.predict_proba(valid[features])[:, 1]

    return run


def _threshold_from_last_origin(build, params, features, train: pd.DataFrame, seed: int) -> float:
    """F1-optimal threshold on the newest training origin, from a model that excludes it."""
    last = train["origin_year"].max()
    early, late = train.loc[train["origin_year"] < last], train.loc[train["origin_year"] == last]
    probe = build(params, features, seed).fit(*_xy(early, features))
    return best_f1_threshold(late["label"].astype(int), probe.predict_proba(late[features])[:, 1])


def select_hyperparameters(
    table: pd.DataFrame, features: list[str], cfg: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Pick each family's parameters by mean validation PR-AUC over expanding folds."""
    seed = cfg["model"]["random_seed"]
    chosen: dict[str, dict[str, Any]] = {}
    for spec in model_specs():
        for params in _grid(spec.grid):
            scores = _cross_validate(table, cfg, _fit_predict(spec.build, params, features, seed))
            summary = {
                "params": params,
                **_mean_scores(scores),
                "per_fold_pr_auc": [m.pr_auc for m in scores],
            }
            spec.results.append(summary)
            log.info(
                "%s %s -> PR-AUC %.4f, log loss %.4f",
                spec.name,
                params,
                summary["pr_auc"],
                summary["log_loss"],
            )
        best = max(spec.results, key=lambda r: (round(r["pr_auc"], 4), -r["log_loss"]))
        chosen[spec.name] = {"params": best["params"], "cv": best, "all": spec.results}
    return chosen


def baseline_cv(table: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    def rule_fit_predict(rule: str):
        def run(train: pd.DataFrame, valid: pd.DataFrame) -> np.ndarray:
            return RuleBaseline(rule).fit(train, train["label"]).predict_proba(valid)[:, 1]

        return run

    return {
        f"baseline_{rule}": _mean_scores(_cross_validate(table, cfg, rule_fit_predict(rule)))
        for rule in RuleBaseline.RULES
    }


def fit_with_optional_calibration(
    build, params, features, train: pd.DataFrame, seed: int, calibrate: bool
) -> CalibratedModel:
    """Calibrator is fitted on the newest training origin using a model that did not
    see it; the final model is then refit on all training origins."""
    calibrator = None
    if calibrate:
        last = train["origin_year"].max()
        early, late = (
            train.loc[train["origin_year"] < last],
            train.loc[train["origin_year"] == last],
        )
        probe = build(params, features, seed).fit(*_xy(early, features))
        calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(
            probe.predict_proba(late[features])[:, 1], late["label"].astype(int)
        )
    model = build(params, features, seed).fit(*_xy(train, features))
    return CalibratedModel(model, calibrator)


def rolling_test(
    table: pd.DataFrame,
    features: list[str],
    chosen: dict[str, dict[str, Any]],
    cfg: dict[str, Any],
    calibrate: dict[str, bool],
) -> dict[str, Any]:
    """Score each test origin once with models trained on all earlier origins."""
    seed = cfg["model"]["random_seed"]
    builders = {s.name: s.build for s in model_specs()}
    results: dict[str, Any] = {}
    for test_origin in cfg["model"]["test_origins"]:
        train = table.loc[table["origin_year"] < test_origin]
        test = table.loc[table["origin_year"] == test_origin]
        assert_no_temporal_overlap(train, test)
        y_test = test["label"].astype(int).to_numpy()
        entry: dict[str, Any] = {"n_train": len(train), "n_test": len(test)}
        for rule in RuleBaseline.RULES:
            m = RuleBaseline(rule).fit(train, train["label"])
            prob = m.predict_proba(test)[:, 1]
            entry[f"baseline_{rule}"] = {
                **compute_metrics(
                    y_test, prob, threshold=0.5 * (m.rate_true_ + m.rate_false_)
                ).to_dict(),
            }
        for name, info in chosen.items():
            threshold = _threshold_from_last_origin(
                builders[name], info["params"], features, train, seed
            )
            model = fit_with_optional_calibration(
                builders[name], info["params"], features, train, seed, calibrate.get(name, False)
            )
            prob = model.predict_proba(test[features])[:, 1]
            metrics = compute_metrics(y_test, prob, threshold=threshold).to_dict()
            metrics["roc_auc_ci"] = bootstrap_ci(y_test, prob, "roc_auc", seed=seed)
            metrics["pr_auc_ci"] = bootstrap_ci(y_test, prob, "pr_auc", seed=seed)
            metrics["reliability"] = reliability_table(y_test, prob)
            metrics["by_history"] = segment_metrics(test, prob, threshold)
            entry[name] = metrics
            log.info(
                "Test FY%d origin, %s: ROC-AUC %.4f PR-AUC %.4f Brier %.4f",
                test_origin,
                name,
                metrics["roc_auc"],
                metrics["pr_auc"],
                metrics["brier"],
            )
        results[str(test_origin)] = entry
    return results


def calibration_check(
    table: pd.DataFrame, features: list[str], chosen: dict[str, dict[str, Any]], cfg: dict[str, Any]
) -> dict[str, Any]:
    """Decide per model whether isotonic calibration helps, using validation origins only."""
    seed = cfg["model"]["random_seed"]
    builders = {s.name: s.build for s in model_specs()}
    eval_origin = max(cfg["model"]["cv_validation_origins"])
    train = table.loc[table["origin_year"] < eval_origin]
    valid = table.loc[table["origin_year"] == eval_origin]
    out = {}
    for name, info in chosen.items():
        res = {}
        for calibrate in (False, True):
            m = fit_with_optional_calibration(
                builders[name], info["params"], features, train, seed, calibrate
            )
            prob = m.predict_proba(valid[features])[:, 1]
            met = compute_metrics(valid["label"].astype(int), prob)
            res["isotonic" if calibrate else "raw"] = {
                "brier": met.brier,
                "ece": met.ece,
                "log_loss": met.log_loss,
            }
        res["use_calibration"] = res["isotonic"]["brier"] < res["raw"]["brier"] - 1e-4
        out[name] = res
        log.info(
            "Calibration %s: raw Brier %.4f / ECE %.4f, isotonic Brier %.4f / ECE %.4f",
            name,
            res["raw"]["brier"],
            res["raw"]["ece"],
            res["isotonic"]["brier"],
            res["isotonic"]["ece"],
        )
    return out


def feature_group_ablation(
    table: pd.DataFrame, chosen_params: dict[str, Any], cfg: dict[str, Any]
) -> dict[str, Any]:
    """Validation scores of XGBoost with feature groups added cumulatively."""
    seed = cfg["model"]["random_seed"]
    groups = [g for g in FEATURE_GROUPS if all(f in table.columns for f in FEATURE_GROUPS[g])]
    out = {}
    for i in range(len(groups)):
        features = [f for g in groups[: i + 1] for f in FEATURE_GROUPS[g]]
        scores = _cross_validate(table, cfg, _fit_predict(_xgb, chosen_params, features, seed))
        out["+".join(groups[: i + 1])] = _mean_scores(scores)
    return out


def score_without_dol(
    table: pd.DataFrame, params: dict[str, Any], cfg: dict[str, Any]
) -> dict[str, Any]:
    """XGBoost on the same test rows with USCIS history and industry features only."""
    seed = cfg["model"]["random_seed"]
    features = FEATURE_GROUPS["uscis_history"] + FEATURE_GROUPS["industry"]
    out = {}
    for test_origin in cfg["model"]["test_origins"]:
        train = table.loc[table["origin_year"] < test_origin]
        test = table.loc[table["origin_year"] == test_origin]
        prob = _fit_predict(_xgb, params, features, seed)(train, test)
        y = test["label"].astype(int).to_numpy()
        m = compute_metrics(y, prob)
        out[str(test_origin)] = {
            "pr_auc": m.pr_auc,
            "roc_auc": m.roc_auc,
            "brier": m.brier,
            "pr_auc_ci": bootstrap_ci(y, prob, "pr_auc", seed=seed),
        }
    return out


def choose_final_model(chosen: dict[str, dict[str, Any]], tolerance: float = 0.002) -> str:
    """Pick the deployed model from validation results only.

    Candidates are models within ``tolerance`` PR-AUC of the best. Logistic regression wins
    if it is a candidate (simplest, most transparent); otherwise the candidate with the
    lowest validation log loss wins, since the app displays probabilities.
    """
    best = max(info["cv"]["pr_auc"] for info in chosen.values())
    candidates = [n for n, info in chosen.items() if info["cv"]["pr_auc"] >= best - tolerance]
    if "logistic_regression" in candidates:
        return "logistic_regression"
    return min(candidates, key=lambda n: chosen[n]["cv"]["log_loss"])


HISTORY_SEGMENTS = {"1 active year": (1, 1), "2-3 active years": (2, 3), "4+ active years": (4, 99)}


def segment_metrics(test: pd.DataFrame, prob: np.ndarray, threshold: float) -> dict[str, Any]:
    """Test metrics by length of filing history, used to justify reliability labels."""
    out = {}
    years = test["init_active_years_all"].to_numpy()
    y = test["label"].astype(int).to_numpy()
    for name, (lo, hi) in HISTORY_SEGMENTS.items():
        mask = (years >= lo) & (years <= hi)
        if mask.sum() > 100 and len(np.unique(y[mask])) == 2:
            m = compute_metrics(y[mask], prob[mask], threshold)
            out[name] = {
                "n": m.n,
                "positive_rate": m.positive_rate,
                "roc_auc": m.roc_auc,
                "pr_auc": m.pr_auc,
                "brier": m.brier,
                "ece": m.ece,
            }
    return out


def main() -> None:
    cfg = copy.deepcopy(load_config())
    paths = get_paths()
    seed = cfg["model"]["random_seed"]
    start = time.time()
    table = pd.read_parquet(paths.processed / "modelling_table.parquet")
    groups = [g for g, cols in FEATURE_GROUPS.items() if all(c in table.columns for c in cols)]
    features = [f for g in groups for f in FEATURE_GROUPS[g]]
    if "lca" in groups:
        # Origins before the first year of DOL files are excluded: their DOL features
        # would be missing for every row, which the model would learn as a year effect.
        dol_first = int(table.loc[table["lca_cases"].notna(), "origin_year"].min())
        cfg["model"]["first_origin"] = max(cfg["model"]["first_origin"], dol_first)
    labelled = prepare_frame(
        table.loc[table["label"].notna() & (table["origin_year"] >= cfg["model"]["first_origin"])]
    )
    log.info(
        "Feature groups %s; %d features; %d labelled rows from origin %d",
        groups,
        len(features),
        len(labelled),
        cfg["model"]["first_origin"],
    )

    baselines = baseline_cv(labelled, cfg)
    chosen = select_hyperparameters(labelled, features, cfg)
    calibration = calibration_check(labelled, features, chosen, cfg)
    use_cal = {k: v["use_calibration"] for k, v in calibration.items()}
    ablation = feature_group_ablation(labelled, chosen["xgboost"]["params"], cfg)
    final_name = choose_final_model(chosen)
    test = rolling_test(labelled, features, chosen, cfg, use_cal)
    without_dol = (
        score_without_dol(labelled, chosen["xgboost"]["params"], cfg) if "lca" in groups else None
    )

    # Deployment model: every labelled origin; calibrator fitted on the newest one.
    builders = {s.name: s.build for s in model_specs()}
    deploy = fit_with_optional_calibration(
        builders[final_name],
        chosen[final_name]["params"],
        features,
        labelled,
        seed,
        use_cal[final_name],
    )
    deploy_threshold = _threshold_from_last_origin(
        builders[final_name], chosen[final_name]["params"], features, labelled, seed
    )

    paths.artifacts.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": deploy,
            "features": features,
            "name": final_name,
            "threshold": deploy_threshold,
            "trained_origins": sorted(labelled["origin_year"].unique().tolist()),
        },
        paths.artifacts / "model.joblib",
        compress=3,
    )
    report = {
        "feature_groups": groups,
        "first_origin": cfg["model"]["first_origin"],
        "task": "P(employer has >=1 initial-employment H-1B worker decision in FY t+1)",
        "final_model": final_name,
        "final_params": chosen[final_name]["params"],
        "deploy_threshold": deploy_threshold,
        "features": features,
        "n_labelled_rows": len(labelled),
        "rows_per_origin": labelled.groupby("origin_year").size().to_dict(),
        "positive_rate_per_origin": labelled.groupby("origin_year")["label"]
        .mean()
        .astype(float)
        .round(4)
        .to_dict(),
        "cv_validation_origins": cfg["model"]["cv_validation_origins"],
        "test_origins": cfg["model"]["test_origins"],
        "baselines_cv": baselines,
        "model_selection_cv": {
            k: {
                "params": v["params"],
                **{
                    m: v["cv"][m]
                    for m in ("pr_auc", "roc_auc", "log_loss", "brier", "per_fold_pr_auc")
                },
                "grid": v["all"],
            }
            for k, v in chosen.items()
        },
        "calibration_check": calibration,
        "feature_group_ablation": ablation,
        "test": test,
        "test_xgboost_without_dol": without_dol,
        "runtime_seconds": round(time.time() - start, 1),
    }
    with open(paths.artifacts / "metrics.json", "w") as f:
        json.dump(report, f, indent=2, default=str)
    log.info("Final model: %s. Done in %.0fs", final_name, time.time() - start)


if __name__ == "__main__":
    setup_logging()
    main()
