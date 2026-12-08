"""Generate the analysis notebooks from cell sources (keeps notebooks reviewable in diffs).

Run: python scripts/make_notebooks.py && jupyter nbconvert --execute --inplace notebooks/*.ipynb
"""

import subprocess
from pathlib import Path

import nbformat as nbf

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"

SETUP = """\
import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from visalens.config import get_paths, load_config

warnings.filterwarnings("ignore", category=FutureWarning)
sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.float_format", "{:,.3f}".format)
paths = get_paths()
cfg = load_config()"""


def notebook(name: str, cells: list[tuple[str, str]]) -> None:
    nb = nbf.v4.new_notebook()
    nb["cells"] = [
        nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src)
        for kind, src in cells
    ]
    nb["metadata"]["kernelspec"] = {
        "name": "python3",
        "display_name": "Python 3",
        "language": "python",
    }
    nbf.write(nb, NB_DIR / name)


notebook(
    "01_exploratory_data_analysis.ipynb",
    [
        (
            "md",
            "# 01 · Exploratory data analysis: USCIS H-1B Employer Data Hub\n\n"
            "Goal: understand the shape of the data before defining a prediction task. "
            "Questions: How much H-1B activity is there per year? How concentrated is it? "
            "How persistent is an employer's filing from one year to the next? Did policy "
            "periods visibly change denial rates?",
        ),
        ("code", SETUP),
        (
            "code",
            "hub = pd.read_parquet(paths.processed / 'uscis_hub_entities.parquet')\n"
            "print(hub.shape)\nhub.head()",
        ),
        (
            "md",
            "## Volume and denial rates by fiscal year\n\nCounts are workers on petitions with "
            "a first decision that year. Initial = new employment + new concurrent + change "
            "of employer.",
        ),
        (
            "code",
            "yearly = hub.groupby('fiscal_year')[['initial_approval', 'initial_denial',\n"
            "                                      'continuing_approval', 'continuing_denial']].sum()\n"
            "yearly['initial_denial_rate'] = yearly.initial_denial / (yearly.initial_approval + yearly.initial_denial)\n"
            "yearly['continuing_denial_rate'] = yearly.continuing_denial / (yearly.continuing_approval + yearly.continuing_denial)\n"
            "yearly['employers_with_initial'] = hub[hub.initial_approval + hub.initial_denial > 0].groupby('fiscal_year').entity_id.nunique()\n"
            "yearly",
        ),
        (
            "code",
            "fig, axes = plt.subplots(1, 2, figsize=(13, 4))\n"
            "yearly[['initial_approval', 'continuing_approval']].plot(kind='bar', ax=axes[0])\n"
            "axes[0].set_title('Workers approved by fiscal year'); axes[0].set_xlabel('')\n"
            "yearly[['initial_denial_rate', 'continuing_denial_rate']].plot(marker='o', ax=axes[1])\n"
            "axes[1].set_title('Denial rate on first decision'); axes[1].yaxis.set_major_formatter('{x:.0%}')\n"
            "plt.tight_layout()",
        ),
        (
            "md",
            "Denial rates peaked in FY2018–FY2019 and fell sharply in FY2020–FY2021. That is a "
            "policy-driven regime change (USCIS adjudication guidance changed in that "
            "period), and it is the first sign that **employer behaviour and outcomes are "
            "not stationary**, which is why the model is validated on later years rather "
            "than with random splits.",
        ),
        (
            "md",
            "## Concentration\n\nA handful of employers account for a large share of workers. "
            "The long tail of small employers matters for students, but their behaviour is "
            "noisier.",
        ),
        (
            "code",
            "fy = int(hub.fiscal_year.max()) - 1\n"
            "per_emp = hub[hub.fiscal_year == fy].groupby('entity_id').initial_approval.sum().sort_values(ascending=False)\n"
            "per_emp = per_emp[per_emp > 0]\n"
            "share = per_emp.cumsum() / per_emp.sum()\n"
            "for k in [10, 100, 1000]:\n"
            "    print(f'Top {k:>5} employers: {share.iloc[k - 1]:.1%} of FY{fy} initial approvals')\n"
            "print(f'{len(per_emp):,} employers had >= 1 initial approval; median {per_emp.median():.0f}')\n"
            "ax = (per_emp.clip(upper=200)).plot.hist(bins=50, log=True, figsize=(7, 3.5))\n"
            "ax.set_title(f'Initial approvals per employer, FY{fy} (clipped at 200, log y)')",
        ),
        (
            "md",
            "## Persistence: does filing this year predict filing next year?\n\n"
            "This is the core intuition behind the baseline model.",
        ),
        (
            "code",
            "table = pd.read_parquet(paths.processed / 'modelling_table.parquet')\n"
            "lab = table[table.label.notna()]\n"
            "pd.crosstab(lab.init_t > 0, lab.label, normalize='index').rename_axis(\n"
            "    index='filed in year t', columns='files in t+1')",
        ),
        (
            "code",
            "rate = lab.groupby(pd.cut(lab.init_t, [-1, 0, 1, 2, 5, 10, 50, 1e6]), observed=True).label.agg(['mean', 'size'])\n"
            "rate.columns = ['P(files next year)', 'rows']\nrate",
        ),
        (
            "md",
            "Persistence rises steeply with volume: employers with more than ~10 initial "
            "workers almost always file again, while single-petition employers usually do "
            "not. Most eligible rows are small employers, so the positive rate is about 30%. "
            "This imbalance is moderate, so the models are trained on the natural class "
            "distribution (keeping probabilities calibrated) and evaluated with PR-AUC in "
            "addition to ROC-AUC.",
        ),
        (
            "code",
            "lab.groupby('origin_year').label.agg(['mean', 'size']).rename(columns={'mean': 'positive rate'})",
        ),
        ("md", "## Industry mix"),
        (
            "code",
            "sectors = pd.read_parquet(paths.interim / 'naics_sectors.parquet').set_index('naics2').sector\n"
            "ind = hub[hub.fiscal_year == fy].groupby('naics2').initial_approval.sum().sort_values(ascending=False).head(10)\n"
            "ind.index = ind.index.map(lambda c: f'{c} {sectors.get(c, \"\")[:40]}')\n"
            "ind.plot.barh(figsize=(8, 4)).invert_yaxis()",
        ),
    ],
)

notebook(
    "02_feature_engineering.ipynb",
    [
        (
            "md",
            "# 02 · Feature engineering\n\nEvery feature is computed per (employer, origin year "
            "t) from data for fiscal years ≤ t. The label is whether the employer has any "
            "initial-employment decision in t + 1. This notebook checks that features carry "
            "signal and that none of them leak the future.",
        ),
        ("code", SETUP + "\nfrom visalens.models.train import FEATURE_GROUPS"),
        (
            "code",
            "table = pd.read_parquet(paths.processed / 'modelling_table.parquet')\n"
            "lab = table[table.label.notna()].copy()\n"
            "features = [f for g in FEATURE_GROUPS.values() for f in g if f in lab.columns]\n"
            "lab[features].describe().T",
        ),
        (
            "md",
            "## Univariate signal\n\nPositive rate by feature bucket. A useful feature shows a "
            "clear monotone or step pattern.",
        ),
        (
            "code",
            "fig, axes = plt.subplots(2, 3, figsize=(14, 7))\n"
            "for ax, f in zip(axes.ravel(), ['init_active_years_3y', 'init_streak', 'init_active_years_all',\n"
            "                               'years_since_last_initial', 'change_employer_share_3y', 'init_denial_rate_3y'], strict=True):\n"
            "    x = lab[f]\n"
            "    b = x if x.nunique() <= 14 else pd.qcut(x.rank(method='first'), 8, labels=False)\n"
            "    lab.groupby(b).label.mean().plot(ax=ax, marker='o')\n"
            "    ax.set_title(f); ax.set_ylabel('P(label=1)'); ax.set_xlabel('')\n"
            "plt.tight_layout()",
        ),
        (
            "md",
            "Consistency features (active years, streak) separate the classes well. "
            "Employers whose initial filings are mostly **change of employer** transfers "
            "behave differently from those filing for new employment: transfers are "
            "cheaper and not subject to the cap lottery.",
        ),
        (
            "md",
            "## Correlation between features\n\nTree models tolerate correlated features; for "
            "logistic regression, strong collinearity makes individual coefficients "
            "unstable (though predictions stay fine). Spearman correlation is used because "
            "counts are heavy-tailed.",
        ),
        (
            "code",
            "num = [f for f in features if f != 'naics2']\n"
            "corr = lab[num].sample(100_000, random_state=0).corr(method='spearman')\n"
            "plt.figure(figsize=(11, 9)); sns.heatmap(corr, cmap='RdBu_r', center=0, square=True, cbar_kws={'shrink': .6})",
        ),
        (
            "md",
            "## Leakage checks\n\n1. *Temporal:* features at t must not change when data "
            "after t changes. This is enforced by a unit test "
            "(`tests/test_features.py::test_no_future_information_in_features`).\n"
            "2. *Industry:* NAICS sector is taken as of year t (carried forward), not the "
            "employer's all-time most common sector.\n"
            "3. *Target leakage by construction:* `next_initial_total` is stored for analysis "
            "but is not in any feature group. The check below asserts it.",
        ),
        (
            "code",
            "assert 'next_initial_total' not in features and 'label' not in features\n"
            "leaky = [f for f in features if f != 'naics2' and abs(lab[f].corr(lab.label)) > 0.9]\n"
            "print('Features with |corr| > 0.9 to the label:', leaky or 'none')",
        ),
        (
            "md",
            "## Missing values\n\nMissing values are meaningful here, not errors: e.g. a "
            "continuing denial rate is undefined when an employer had no continuing "
            "decisions. Linear models get median imputation plus a missing-indicator "
            "column (both fitted on training folds only); tree models receive the same "
            "treatment for consistency.",
        ),
        ("code", "lab[features].isna().mean().sort_values(ascending=False).head(8)"),
    ],
)

notebook(
    "03_model_comparison.ipynb",
    [
        (
            "md",
            "# 03 · Model comparison and temporal evaluation\n\nResults below are read from "
            "`artifacts/metrics.json`, produced by `python -m visalens.models.train`. "
            "Nothing in this notebook re-tunes models on test data.",
        ),
        ("code", SETUP),
        (
            "code",
            "m = json.loads((paths.artifacts / 'metrics.json').read_text())\n"
            "print('Feature groups:', m['feature_groups'])\n"
            "print('Rows per origin:', m['rows_per_origin'])\n"
            "print('Final model:', m['final_model'], m['final_params'])",
        ),
        (
            "md",
            "## Validation (model selection)\n\nExpanding-window folds: train on every origin "
            "before the validation origin.",
        ),
        (
            "code",
            "cv = pd.DataFrame({k: {x: v[x] for x in ['pr_auc', 'roc_auc', 'log_loss', 'brier']}\n"
            "                   for k, v in {**m['baselines_cv'], **m['model_selection_cv']}.items()}).T\n"
            "cv.sort_values('pr_auc')",
        ),
        (
            "code",
            "grid = pd.concat({k: pd.DataFrame(v['grid']) for k, v in m['model_selection_cv'].items()})\n"
            "grid[['params', 'pr_auc', 'log_loss']]",
        ),
        ("md", "## Held-out test origins"),
        (
            "code",
            "rows = []\nfor origin, entry in m['test'].items():\n"
            "    for model, r in entry.items():\n"
            "        if isinstance(r, dict):\n"
            "            rows.append({'test_origin': origin, 'model': model, **{k: r[k] for k in\n"
            "                ['roc_auc', 'pr_auc', 'brier', 'log_loss', 'ece', 'f1', 'precision', 'recall', 'accuracy', 'positive_rate']}})\n"
            "test = pd.DataFrame(rows)\ntest",
        ),
        (
            "code",
            "fig, axes = plt.subplots(1, 3, figsize=(15, 4))\n"
            "for ax, metric in zip(axes, ['roc_auc', 'pr_auc', 'brier'], strict=True):\n"
            "    sns.barplot(test, x='model', y=metric, hue='test_origin', ax=ax)\n"
            "    ax.tick_params(axis='x', rotation=30); ax.set_xlabel('')\n"
            "plt.tight_layout()",
        ),
        (
            "md",
            "## Uncertainty\n\n95% bootstrap intervals for the test ROC-AUC and PR-AUC "
            "(resampling employers). Overlapping intervals mean the difference between two "
            "models is not meaningful at this sample size.",
        ),
        (
            "code",
            "ci = [{'test_origin': o, 'model': k, 'roc_auc_ci': e[k]['roc_auc_ci'], 'pr_auc_ci': e[k]['pr_auc_ci']}\n"
            "      for o, e in m['test'].items() for k in ['logistic_regression', 'random_forest', 'xgboost']]\n"
            "pd.DataFrame(ci)",
        ),
        (
            "md",
            "## Feature-group ablation\n\nValidation PR-AUC as feature groups are added "
            "in order. LCA features carry almost all of the gain over USCIS history alone; "
            "PERM and industry add very little.",
        ),
        ("code", "pd.DataFrame(m['feature_group_ablation']).T"),
        (
            "md",
            "## Calibration check\n\nIsotonic recalibration was fitted on the most recent "
            "training origin and evaluated on the next one.",
        ),
        (
            "code",
            "pd.DataFrame({k: {'raw_brier': v['raw']['brier'], 'iso_brier': v['isotonic']['brier'],\n"
            "                  'raw_ece': v['raw']['ece'], 'iso_ece': v['isotonic']['ece'], 'use': v['use_calibration']}\n"
            "              for k, v in m['calibration_check'].items()}).T",
        ),
    ],
)

notebook(
    "04_error_analysis_and_interpretation.ipynb",
    [
        (
            "md",
            "# 04 · Error analysis and interpretation\n\nRefits the selected configuration on "
            "origins before the last test origin (exactly as in the test protocol), then "
            "studies where it is right, where it is wrong, and what it relies on.",
        ),
        (
            "code",
            SETUP + "\nimport shap\nfrom sklearn.metrics import precision_recall_curve, roc_curve\n"
            "from visalens.models.explain import attributions, global_importance\n"
            "from visalens.models.train import FEATURE_GROUPS, model_specs, prepare_frame, RuleBaseline",
        ),
        (
            "code",
            "m = json.loads((paths.artifacts / 'metrics.json').read_text())\n"
            "table = pd.read_parquet(paths.processed / 'modelling_table.parquet')\n"
            "lab = prepare_frame(table[table.label.notna() & (table.origin_year >= m['first_origin'])])\n"
            "features = m['features']\n"
            "test_origin = max(int(o) for o in m['test'])\n"
            "train, test = lab[lab.origin_year < test_origin], lab[lab.origin_year == test_origin]\n"
            "specs = {s.name: s for s in model_specs()}\n"
            "seed = cfg['model']['random_seed']\n"
            "models = {name: specs[name].build(m['model_selection_cv'][name]['params'], features, seed)\n"
            "          .fit(train[features], train.label.astype(int)) for name in ['logistic_regression', 'xgboost']}\n"
            "probs = {k: v.predict_proba(test[features])[:, 1] for k, v in models.items()}\n"
            "base = RuleBaseline('filed_last_year').fit(train, train.label)\n"
            "probs['baseline_filed_last_year'] = base.predict_proba(test)[:, 1]\n"
            "y = test.label.astype(int).to_numpy()",
        ),
        (
            "code",
            "fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))\n"
            "for name, p in probs.items():\n"
            "    fpr, tpr, _ = roc_curve(y, p); axes[0].plot(fpr, tpr, label=name)\n"
            "    pr, rc, _ = precision_recall_curve(y, p); axes[1].plot(rc, pr, label=name)\n"
            "axes[0].plot([0, 1], [0, 1], 'k--', lw=.8); axes[0].set(title='ROC', xlabel='FPR', ylabel='TPR')\n"
            "axes[1].axhline(y.mean(), color='k', ls='--', lw=.8); axes[1].set(title='Precision-recall', xlabel='Recall', ylabel='Precision')\n"
            "axes[1].legend(); plt.tight_layout()",
        ),
        (
            "md",
            "## Where is the model wrong?\n\nPerformance by length of filing history and by "
            "employer size. Employers seen in only one year are the hardest: there is little "
            "history to learn from, which is why the app labels them *limited history*.",
        ),
        (
            "code",
            "p = probs['xgboost']\n"
            "df = test.assign(p=p, y=y, err=np.abs(p - y))\n"
            "df['history'] = pd.cut(df.init_active_years_all, [0, 1, 3, 99], labels=['1 yr', '2-3 yrs', '4+ yrs'])\n"
            "df['size'] = pd.cut(df.init_mean_3y, [0, 1, 5, 25, 1e6], labels=['<=1/yr', '1-5', '5-25', '25+'])\n"
            "from sklearn.metrics import roc_auc_score, brier_score_loss\n"
            "def seg(g):\n"
            "    return pd.Series({'n': len(g), 'positive_rate': g.y.mean(), 'mean_p': g.p.mean(),\n"
            "                      'roc_auc': roc_auc_score(g.y, g.p) if g.y.nunique() > 1 else np.nan,\n"
            "                      'brier': brier_score_loss(g.y, g.p)})\n"
            "display(df.groupby('history', observed=True).apply(seg))\n"
            "df.groupby('size', observed=True).apply(seg)",
        ),
        ("md", "### Largest misses"),
        (
            "code",
            "cols = ['entity_id', 'init_t', 'init_t1', 'init_t2', 'init_streak', 'cont_t', 'p', 'y', 'next_initial_total']\n"
            "print('Confident \"will file\" but did not:')\n"
            "display(df[df.y == 0].nlargest(8, 'p')[cols])\n"
            "print('Confident \"will not file\" but did:')\n"
            "display(df[df.y == 1].nsmallest(8, 'p')[cols])",
        ),
        (
            "md",
            "Large employers that were predicted to file and did not are worth a manual look: "
            "several are likely **renamings or restructurings** (the old legal entity stops "
            "filing and a new one starts), which the label counts as a stop. For example, "
            "Juniper Networks (both of its legal entities above) was acquired by HPE in 2025. This is a data "
            "limitation, not purely a model error.",
        ),
        ("md", "## Calibration"),
        (
            "code",
            "from sklearn.calibration import calibration_curve\n"
            "plt.figure(figsize=(5, 5)); plt.plot([0, 1], [0, 1], 'k--', lw=.8)\n"
            "for name in ['logistic_regression', 'xgboost']:\n"
            "    obs, pred = calibration_curve(y, probs[name], n_bins=10)\n"
            "    plt.plot(pred, obs, marker='o', label=name)\n"
            "plt.xlabel('Predicted'); plt.ylabel('Observed'); plt.legend(); plt.title(f'Calibration, test origin FY{test_origin}')",
        ),
        (
            "md",
            "## SHAP: what the model relies on\n\nTreeSHAP gives exact Shapley values for tree "
            "ensembles: each prediction's log-odds is decomposed into a base value plus one "
            "contribution per feature.",
        ),
        (
            "code",
            "sample = test.sample(5000, random_state=0)\n"
            "contrib = attributions(models['xgboost'], sample[features], features)\n"
            "global_importance(contrib).head(12).plot.barh(figsize=(7, 5)).invert_yaxis()",
        ),
        (
            "code",
            "prep = models['xgboost'].named_steps['prep']\n"
            "Xt = pd.DataFrame(prep.transform(sample[features]), columns=prep.get_feature_names_out())\n"
            "sv = shap.TreeExplainer(models['xgboost'].named_steps['model']).shap_values(Xt)\n"
            "shap.summary_plot(sv, Xt, max_display=12, show=False); plt.tight_layout()",
        ),
        (
            "md",
            "Reading the summary plot: each dot is an employer; red is a high feature value. "
            "The largest contributions come from DOL Labor Condition Applications: LCA "
            "positions for new hires or transfers, total LCA positions and LCAs decided in the "
            "July-September quarter push the forecast up. An LCA is filed months before the "
            "petition it supports, so this is a leading indicator that is public before the "
            "forecast is made, not leakage. Recent USCIS volume and consistency come next. "
            "These are **associations** learned from history; they do not mean that filing "
            "more LCAs causes petitions next year.",
        ),
        (
            "md",
            "## Linear model coefficients (for comparison)\n\nStandardized coefficients of "
            "the logistic regression: one unit = one standard deviation of the "
            "(log-transformed) feature.",
        ),
        (
            "code",
            "lr = models['logistic_regression']\n"
            "coef = pd.Series(lr.named_steps['model'].coef_[0], index=lr.named_steps['prep'].get_feature_names_out())\n"
            "coef.reindex(coef.abs().sort_values(ascending=False).index).head(15)",
        ),
    ],
)
notebook(
    "05_volume_regression.ipynb",
    [
        (
            "md",
            "# 05 · Investigation: is forecasting filing *volume* useful?\n\n"
            "Secondary question from the project brief. Target: number of initial-employment "
            "workers decided in t + 1 (`next_initial_total`). Same eligible population, same "
            "features and the same temporal protocol (train on origins before the test "
            "origin). Compared against naive persistence forecasts.",
        ),
        (
            "code",
            SETUP + "\nfrom scipy.stats import spearmanr\nfrom xgboost import XGBRegressor\n"
            "from visalens.models.train import make_preprocessor, prepare_frame",
        ),
        (
            "code",
            "m = json.loads((paths.artifacts / 'metrics.json').read_text())\n"
            "table = pd.read_parquet(paths.processed / 'modelling_table.parquet')\n"
            "lab = prepare_frame(table[table.label.notna() & (table.origin_year >= m['first_origin'])])\n"
            "features = m['features']\n"
            "test_origin = max(int(o) for o in m['test'])\n"
            "train, test = lab[lab.origin_year < test_origin], lab[lab.origin_year == test_origin]\n"
            "y_train, y_test = train.next_initial_total.to_numpy(), test.next_initial_total.to_numpy()",
        ),
        (
            "md",
            "Counts are extremely skewed (most employers file 0-2, a few file thousands), so a "
            "Tweedie objective (a compound Poisson-gamma likelihood with a log link) is a "
            "natural choice. It models zeros and large counts in one distribution.",
        ),
        (
            "code",
            "prep = make_preprocessor(features, scale=False)\n"
            "Xtr, Xte = prep.fit_transform(train[features]), prep.transform(test[features])\n"
            "reg = XGBRegressor(objective='reg:tweedie', tweedie_variance_power=1.3, n_estimators=400,\n"
            "                   max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,\n"
            "                   random_state=cfg['model']['random_seed'], n_jobs=-1).fit(Xtr, y_train)\n"
            "preds = {\n"
            "    'persistence: same as year t': test.init_t.to_numpy(),\n"
            "    'persistence: 3-year mean': test.init_mean_3y.to_numpy(),\n"
            "    'XGBoost Tweedie': reg.predict(Xte),\n"
            "}\n"
            "def scores(p):\n"
            "    return {'MAE (workers)': np.mean(np.abs(p - y_test)),\n"
            "            'RMSE log1p': np.sqrt(np.mean((np.log1p(p) - np.log1p(y_test)) ** 2)),\n"
            "            'Spearman': spearmanr(p, y_test).statistic,\n"
            "            'Total predicted / actual': p.sum() / y_test.sum()}\n"
            "pd.DataFrame({k: scores(v) for k, v in preds.items()}).T",
        ),
        (
            "code",
            "big = (test.init_mean_3y >= 25).to_numpy()\n"
            "pd.DataFrame({k: {'MAE, employers averaging 25+/yr': np.mean(np.abs(v[big] - y_test[big])),\n"
            "                  'MAE, all others': np.mean(np.abs(v[~big] - y_test[~big]))}\n"
            "              for k, v in preds.items()}).T",
        ),
        (
            "md",
            "**Reading the result (FY2025 origin, FY2026 target).** With the DOL features, "
            "the Tweedie model beats both persistence forecasts overall: MAE about 1.33 vs 1.56 "
            "workers, RMSE log1p about 0.43 vs 0.59-0.61, Spearman about 0.66 vs 0.56, and the "
            "FY2026 total within 1%. (Without DOL features it did not beat 'same as last year' "
            "on MAE.) It is still worse than persistence for employers averaging 25+ workers a "
            "year (MAE about 40 vs 37): large employers' volume depends on lottery outcomes and "
            "policy changes (e.g. the September 2025 fee proclamation) that past filings cannot "
            "anticipate. The MVP keeps the classifier as the primary model; a volume forecast "
            "for small and mid-sized employers is a reasonable next step on the roadmap. Exact "
            "figures are in the tables above.",
        ),
    ],
)
# Keep generated code consistent with the repository's Ruff settings.
subprocess.run(["ruff", "format", str(NB_DIR)], check=True)
subprocess.run(["ruff", "check", "--fix", "--quiet", str(NB_DIR)], check=True)
print("notebooks written to", NB_DIR)
