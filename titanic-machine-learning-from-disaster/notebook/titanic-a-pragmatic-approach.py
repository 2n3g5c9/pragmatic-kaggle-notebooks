# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -_uuid,-scrolled,-trusted
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Titanic: A Pragmatic Approach
#
# Overview of the problem: https://www.kaggle.com/competitions/titanic
#
# ### Acknowledgments
# This notebook builds on several classic Titanic Kaggle kernels alongside a few recent tabular ML papers:
# * [A Data Science Framework: To Achieve 99% Accuracy](https://www.kaggle.com/code/ldfreeman3/a-data-science-framework-to-achieve-99-accuracy) by LD Freeman
# * [Titanic Top 4% with ensemble modeling](https://www.kaggle.com/code/yassineghouzam/titanic-top-4-with-ensemble-modeling) by Yassine Ghouzam
# * [Titanic: 2nd degree families and majority voting](https://www.kaggle.com/code/erikbruin/titanic-2nd-degree-families-and-majority-voting) by Erik Bruin
# * [Pytanic](https://www.kaggle.com/code/headsortails/pytanic) by Heads or Tails
# * [Divide and Conquer [0.82296]](https://www.kaggle.com/code/pliptor/divide-and-conquer-0-82296) by Oscar Takeshita
# * [Titanic [0.82] - [0.83]](https://www.kaggle.com/code/konstantinmasich/titanic-0-82-0-83) by Konstantin
# * Papers and methods used here: TabICLv2 (Qu et al., 2025/2026), RealMLP (Holzmüller et al., NeurIPS 2024), TabArena post-hoc ensembling (Erickson et al., 2025), GPBoost (Sigrist, JMLR 2022), MIA missingness handling (Josse et al., 2024), CORP reliability decomposition (Dimitriadis et al., PNAS 2021), grouped/LOCO importance (Chamma et al., AAAI 2024), and Bayesian correlated $t$-tests (Benavoli et al., JMLR 2017).

# %% [markdown]
# ## Our data science workflow
# * [Step 1: Problem definition and evaluation setup](#step1)
# * [Step 2: Loading the data](#step2)
# * [Step 3: Exploratory data analysis](#step3)
# * [Step 4: Preprocessing and feature pipeline](#step4)
# * [Step 5: Model comparison, ablations, and nested CV](#step5)
# * [Step 6: Group survival modeling, conformal sets, and submission](#step6)
# * [Conclusions](#conclusions)
#
# > **Summary**
# > * **Data & travel groups:** 891 training and 418 test passengers. Linking passengers who share a `Ticket`, `Cabin`, or non-solo `(Surname, Pclass)` raises unsupervised train-test group overlap from 36.4% (152/418) to 41.9% (175/418).
# > * **Stage 1 (3x5 repeated nested CV across 8 models):** `TabICL v2` without tuning gets the best base Brier score (0.1205), AUC (0.8798), and unseen-group SGKF accuracy (84.1% baseline). Greedy Ensemble Selection (GES) gives 41.5% weight to `TabICL v2` alongside `CatBoost` (18.1%), `Logistic Regression` (10.7%), `LightGBM` (9.9%), `RealMLP` (8.7%), and `XGBoost` (7.9%), reaching 82.9% nested accuracy (0.8783 AUC, 0.1211 Brier, 83.4% nested SGKF).
# > * **Stage 2 (hierarchical group GLMM on GES logits):** Adding random intercepts for `TravelGroupId` raises 3x5 nested CV to 84.6% accuracy (+1.65 pp), 0.8953 AUC, and 0.1129 Brier (Bayesian correlated $t$-test: 94.7% probability of lower Brier, 89.9% of higher accuracy; pooled OOF Brier 0.1111, Spiegelhalter $p = 0.57$). Unseen-group SGKF stays at 83.4%, compared to 80.6% for leave-one-out WCG target encoding.
# > * **Uncertainty & submission:** Mondrian conformal prediction at a 90% per-stratum target gives 91.8% OOF coverage (80.2% singletons, 19.8% uncertain `{0, 1}`, mostly in `male_P1` and `female_P3`). The final submission predicts 36.4% test survival (152/418 vs. 38.4% in train).

# %% [markdown]
# ## Step 1: Defining the problem <a id="step1"></a>
#
# ### Kaggle description (as is)
# The sinking of the RMS Titanic is one of the most infamous shipwrecks in history. On April 15, 1912, during her maiden voyage, the Titanic sank after colliding with an iceberg, killing 1502 out of 2224 passengers and crew. This sensational tragedy shocked the international community and led to better safety regulations for ships.
#
# One of the reasons that the shipwreck led to such loss of life was that there were not enough lifeboats for the passengers and crew. Although there was some element of luck involved in surviving the sinking, some groups of people were more likely to survive than others, such as women, children, and the upper-class.
#
# In this challenge, we ask you to complete the analysis of what sorts of people were likely to survive. In particular, we ask you to apply the tools of machine learning to predict which passengers survived the tragedy.
#
# ### Objective and evaluation setup
# This is a small binary classification problem ($m = 891$ training rows) scored on accuracy on Kaggle, where $y \mid x \sim \mathrm{Bernoulli}(\eta(x))$ and $\eta(x) = P(y = 1 \mid x)$.
#
# With fewer than 900 labeled rows, big hyperparameter grids don't help much, while leakage, noisy accuracy thresholds, and shared family outcomes can easily distort CV. To keep evaluation honest, the notebook follows four rules:
# 1. Fit every preprocessing step inside each CV training fold (conditional `Fare` medians, `Embarked` mode, MICE `Age` imputation, category vocabularies, numeric scaling, ensemble weights, and group random-effect variance).
# 2. Tune inner hyperparameters and ensemble weights on Brier score (`neg_brier_score`) instead of 0-1 accuracy, which is too coarse on ~570-row inner folds.
# 3. Track both `RepeatedStratifiedKFold` (which reflects the 41.9% train-test travel-group overlap) and `StratifiedGroupKFold` (0% group overlap, testing generalization to unseen families), using Benavoli's Bayesian correlated $t$-test with a ROPE to judge differences.
# 4. Use grouped/LOCO importance for correlated inputs, CORP isotonic decomposition (`UNC - DSC + MCB`) for calibration, and Mondrian conformal prediction sets (90% subgroup target) to show where predictions remain uncertain.
#
# For background on binary classification, see [MIT 18.657: Mathematics of Machine Learning](https://ocw.mit.edu/courses/18-657-mathematics-of-machine-learning-fall-2015/pages/lecture-notes/).

# %% [markdown]
# ## Step 2: Gathering the data <a id="step2"></a>
# The data is available online as 3 CSV files at [https://www.kaggle.com/competitions/titanic/data](https://www.kaggle.com/competitions/titanic/data).
#
# The cell below downloads them via the Kaggle CLI if they aren't already cached, and converts the CSVs to local `zstd`-compressed Parquet files under `../input/` (gitignored).

# %%
import subprocess
import zipfile
from pathlib import Path

import polars as pl

input_dir = Path("../input")
input_dir.mkdir(parents=True, exist_ok=True)

required_splits = ("train", "test")
parquet_ready = all((input_dir / f"{split}.parquet").is_file() for split in required_splits)

if parquet_ready:
    print("Cached Parquet files are already on disk.")
else:
    csv_ready = all((input_dir / f"{split}.csv").is_file() for split in required_splits)
    if not csv_ready:
        # Download the files using Kaggle credentials (kaggle auth login / KAGGLE_API_TOKEN)
        result = subprocess.run(
            ["kaggle", "competitions", "download", "-c", "titanic", "-p", str(input_dir)],
            check=False,
        )
        archive = input_dir / "titanic.zip"
        if result.returncode == 0 and archive.is_file():
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(input_dir)
            archive.unlink()
            print("Files downloaded and extracted successfully.")
        elif result.returncode == 0:
            print("Files downloaded successfully.")
        else:
            print("An error occurred during download, check your Kaggle API credentials.")

    if all((input_dir / f"{split}.csv").is_file() for split in required_splits):
        for csv_path in sorted(input_dir.glob("*.csv")):
            parquet_path = csv_path.with_suffix(".parquet")
            tmp_path = parquet_path.with_suffix(".parquet.tmp")
            try:
                pl.read_csv(csv_path).write_parquet(
                    tmp_path,
                    compression="zstd",
                    compression_level=9,
                )
                tmp_path.replace(parquet_path)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise
            csv_path.unlink()
        print("Converted CSV files to zstd-compressed Parquet cache.")

# %% [markdown]
# ## Step 3: Exploratory data analysis <a id="step3"></a>
#
# ### 3.1. Imports and setup
# Data wrangling uses `polars`, shared plotting and table helpers live in [`src/kaggle_style/`](../../src/kaggle_style/), and Titanic-specific plots and stats live in [`titanic_helpers/`](./titanic_helpers/). For modeling we compare five model types: linear, kernel, and forest models from `scikit-learn`, gradient boosted trees (`xgboost`, `lightgbm`, `catboost`), `RealMLP` (`pytabkit`), `TabICLv2` (`tabicl`), and mixed-effects boosting (`gpboost`).

# %%
import importlib.metadata
import logging
import sys
import time
import warnings
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

# Silence noisy warnings from torch, pytabkit, and lightning
warnings.filterwarnings("ignore", message=r".*torch\.jit\.script.*")
warnings.filterwarnings("ignore", module=r"pytabkit.*")
warnings.filterwarnings("ignore", module=r"pytorch_lightning.*")
warnings.filterwarnings("ignore", module=r"lightning_fabric.*")
for _noisy_logger in ("pytorch_lightning", "lightning_fabric"):
    logging.getLogger(_noisy_logger).setLevel(logging.ERROR)

import catboost
import gpboost as gpb
import IPython
import lightgbm as lgb
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import scipy as sp
import sklearn
import torch
import xgboost
from catboost import CatBoostClassifier
from IPython.display import display
from numpy.polynomial.hermite import hermgauss
from pytabkit import RealMLP_TD_Classifier
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit, logsumexp
from scipy.stats import ks_2samp
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_score,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from tabicl import TabICLClassifier
from titanic_helpers import (
    bayesian_correlated_ttest,
    corp_brier_decomposition,
    cramers_v,
    greedy_ensemble_weights,
    mondrian_conformal_oof,
    omega_squared,
    plot_ablation_progression,
    plot_age_survival_distribution,
    plot_baseline_cv_comparison,
    plot_block_importance,
    plot_effect_size_comparison,
    plot_fare_transformation,
    plot_missingness_comparison,
    plot_numerical_correlations,
    plot_oof_diagnostics,
    plot_sex_pclass_age_interaction,
    plot_subgroup_uncertainty_and_gains,
    plot_survival_overview_grid,
    summarize_dataset_schema,
)
from xgboost import XGBClassifier

from kaggle_style import apply_theme, family_badge_styles, render_table

# Polars display settings
pl.Config.set_tbl_cols(20)
pl.Config.set_tbl_rows(20)
pl.Config.set_fmt_str_lengths(80)
pl.Config.set_tbl_width_chars(140)
pl.Config.set_tbl_hide_dataframe_shape(True)
pl.Config.set_tbl_hide_column_data_types(True)
apply_theme()

TABICL_DEVICE = (
    "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
)

print("Runtime & library stack:")
print("-" * 30)
print(f"Python:       {sys.version.split()[0]}")
print(f"Polars:       {pl.__version__}")
print(f"NumPy:        {np.__version__}")
print(f"SciPy:        {sp.__version__}")
print(f"scikit-learn: {sklearn.__version__}")
print(f"XGBoost:      {xgboost.__version__}")
print(f"LightGBM:     {lgb.__version__}")
print(f"CatBoost:     {catboost.__version__}")
print(f"GPBoost:      {gpb.__version__}")
print(f"PyTorch:      {torch.__version__} (TabICL device: {TABICL_DEVICE})")
print(f"TabICL:       {importlib.metadata.version('tabicl')}")
print(f"PyTabKit:     {importlib.metadata.version('pytabkit')}")
print(f"Matplotlib:   {matplotlib.__version__}")
print(f"IPython:      {IPython.__version__}")
print("\nInput directory:", ", ".join(p.name for p in sorted(input_dir.iterdir())))

# %% [markdown]
# ### 3.2. Meet the data
#
# The dataset contains **10 feature columns**, **1 identifier** (`PassengerId`), and **1 binary target** (`Survived`):
#
# | Variable | Definition | Key | Type |
# |----------|------------|-----|------|
# | **Survived** | Survival | 0 = No, 1 = Yes | Binary target |
# | **Pclass** | Ticket class | 1 = 1st, 2 = 2nd, 3 = 3rd | Ordinal |
# | **Name** | Passenger name (contains honorific `Title` & `Surname`) | N/A | Text |
# | **Sex** | Passenger sex | male / female | Categorical |
# | **Age** | Age in years (~20% missing) | N/A | Continuous |
# | **SibSp** | # of siblings / spouses aboard | N/A | Discrete |
# | **Parch** | # of parents / children aboard | N/A | Discrete |
# | **Ticket** | Ticket string (shared across group bookings) | N/A | Mixed |
# | **Fare** | Total group ticket fare (shared by ticket-mates) | N/A | Continuous |
# | **Cabin** | Cabin code (~77% missing; leading letter = deck) | N/A | Mixed |
# | **Embarked** | Port of embarkation | C = Cherbourg, Q = Queenstown, S = Southampton | Categorical |

# %%
train_df = pl.read_parquet(input_dir / "train.parquet")
test_df = pl.read_parquet(input_dir / "test.parquet")

train_surv_rate = float(train_df.select(pl.col("Survived").mean()).item())
print(
    f"Train shape: {train_df.shape} | Test shape: {test_df.shape} | "
    f"Train survival rate: {train_surv_rate:.1%}"
)
render_table(
    train_df.sample(10, seed=0),
    title="Sample training rows",
    subtitle="10 random rows from train.parquet (seed = 0)",
    wrap_columns={"Name"},
    formats={"Fare": "£{:.2f}", "Age": "{:.1f}"},
)

# %%
render_table(
    summarize_dataset_schema(train_df, test_df),
    title="Dataset schema and split summary",
    subtitle="Column types, missing values, unique counts, and training summaries",
    key_column="Column",
)

# %%
plot_missingness_comparison(train_df, test_df)
plt.show()

# %% [markdown]
# Missing values look very similar across train and test: `Cabin` is missing for ~77-78% of rows, `Age` for ~20%, `Embarked` for 2 training rows, and `Fare` for 1 test row (`PassengerId = 1044`, a solo 3rd-class passenger from Southampton).

# %% [markdown]
# ### 3.3. Checking for train-test shift
# Before modeling, let's check whether `train` ($N = 891$) and `test` ($N = 418$) look like draws from the same distribution:
# * **Classifier two-sample test (C2ST):** train 5-fold CV `RandomForest` and `LogisticRegression` models to tell `train` apart from `test` (dropping `PassengerId`) and compare their ROC-AUC against 100 random label permutations. On 891 + 418 rows, the analytical Mann-Whitney SE under the null is `0.017`, so an AUC around `0.53` needs a permutation $p$-value to interpret.
# * **Marginals and feature associations:** run two-sample KS tests on numeric columns, plus unbiased ANOVA $\omega^2$ and Bergsma (2013) bias-corrected Cramér's $\tilde{V}$ so the smaller $N = 418$ test split doesn't inflate effect sizes the way raw $\eta^2$ or uncorrected Cramér's $V$ do.

# %%
# 1. Classifier two-sample test (C2ST) with permutation null
adv_cols = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked", "Cabin"]
adv_df = pl.concat(
    [
        train_df.select(adv_cols).with_columns(pl.lit(0).alias("is_test")),
        test_df.select(adv_cols).with_columns(pl.lit(1).alias("is_test")),
    ]
).with_columns(
    pl.col("Sex").replace_strict({"male": 0, "female": 1}, return_dtype=pl.Int64),
    pl.col("Embarked")
    .fill_null("S")
    .replace_strict({"S": 0, "C": 1, "Q": 2}, return_dtype=pl.Int64),
    pl.col("Cabin").is_not_null().cast(pl.Int64).alias("HasCabin"),
    pl.col("Age").fill_null(-1.0),
    pl.col("Fare").fill_null(-1.0),
)
adv_features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked", "HasCabin"]
X_adv = adv_df.select(adv_features).to_numpy()
y_adv = adv_df["is_test"].to_numpy()

adv_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
rng_c2st = np.random.default_rng(0)
n_perm_c2st = 100

c2st_rows = []
for clf_name, clf in (
    (
        "Random Forest (depth=5)",
        RandomForestClassifier(
            n_estimators=100, max_depth=5, min_samples_leaf=5, random_state=0, n_jobs=-1
        ),
    ),
    (
        "Logistic Regression (scaled)",
        Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=500))]),
    ),
):
    obs_auc = float(cross_val_score(clf, X_adv, y_adv, cv=adv_cv, scoring="roc_auc").mean())
    null_aucs = [
        float(
            cross_val_score(
                clf, X_adv, rng_c2st.permutation(y_adv), cv=adv_cv, scoring="roc_auc"
            ).mean()
        )
        for _ in range(n_perm_c2st)
    ]
    perm_p = (1 + sum(a >= obs_auc for a in null_aucs)) / (n_perm_c2st + 1)
    c2st_rows.append(
        {
            "C2ST Classifier": clf_name,
            "Observed 5-Fold AUC": round(obs_auc, 4),
            "Null Mean ± SD": f"{np.mean(null_aucs):.3f} ± {np.std(null_aucs):.3f}",
            "Perm p-value (100 perms)": round(perm_p, 4),
        }
    )

display_c2st = pl.DataFrame(c2st_rows)
display(
    render_table(
        display_c2st,
        title="Classifier two-sample test (train vs. test)",
        subtitle="5-fold CV ROC-AUC vs. 100-permutation null",
        key_column="C2ST Classifier",
        formats={"Observed 5-Fold AUC": "{:.4f}", "Perm p-value (100 perms)": "{:.4f}"},
    )
)

# 2. Marginal two-sample KS tests for numeric features
ks_rows = []
for col in ["Age", "Fare", "SibSp", "Parch"]:
    tr_v = train_df[col].drop_nulls().to_numpy()
    te_v = test_df[col].drop_nulls().to_numpy()
    stat = ks_2samp(tr_v, te_v)
    ks_rows.append(
        {
            "Feature": col,
            "Train Median": round(float(np.median(tr_v)), 2),
            "Test Median": round(float(np.median(te_v)), 2),
            "KS Statistic": round(float(stat.statistic), 4),
            "KS p-value": round(float(stat.pvalue), 4),
        }
    )
render_table(
    pl.DataFrame(ks_rows),
    title="Two-sample KS tests (train vs. test)",
    subtitle="Numeric feature distributions across train (n = 891) and test (n = 418)",
    key_column="Feature",
    formats={
        "Train Median": "{:.2f}",
        "Test Median": "{:.2f}",
        "KS Statistic": "{:.4f}",
        "KS p-value": "{:.4f}",
    },
)

# %%
# 3. Finite-sample bias-corrected effect sizes (Train vs. Test): ANOVA omega^2 & Bergsma Cramer's V
assoc_rows = []
for cat_col in ["Pclass", "Sex", "Embarked"]:
    for num_col in ["Age", "Fare"]:
        tr_w = omega_squared(train_df, cat_col, num_col)
        te_w = omega_squared(test_df, cat_col, num_col)
        assoc_rows.append(
            {
                "Pair": f"{cat_col} -> {num_col}",
                "Metric": "ANOVA omega^2",
                "Train": round(tr_w, 3),
                "Test": round(te_w, 3),
                "Abs Diff": round(abs(tr_w - te_w), 3),
            }
        )

for col_a, col_b in [
    ("Pclass", "Sex"),
    ("Pclass", "Embarked"),
    ("Sex", "Embarked"),
    ("Pclass", "SibSp"),
    ("Sex", "Parch"),
    ("Sex", "SibSp"),
]:
    tr_v = cramers_v(train_df, col_a, col_b)
    te_v = cramers_v(test_df, col_a, col_b)
    assoc_rows.append(
        {
            "Pair": f"{col_a} <-> {col_b}",
            "Metric": "Bergsma Cramer's V",
            "Train": round(tr_v, 3),
            "Test": round(te_v, 3),
            "Abs Diff": round(abs(tr_v - te_v), 3),
        }
    )

assoc_df = pl.DataFrame(assoc_rows)
plot_effect_size_comparison(assoc_df, len(train_df), len(test_df))
plt.show()

# %% [markdown]
# C2ST shows only weak separability (`RF AUC = 0.5356`, $p = 0.0495$; `LR AUC = 0.5316`, $p = 0.0594`), and none of the marginal KS tests are close to significant ($p > 0.70$). Feature-to-feature associations also match well between splits, with `Pclass -> Fare` ($\omega^2 \approx 0.35\text{-}0.38$) supporting conditional `Fare` imputation.

# %% [markdown]
# ### 3.4. Feature patterns, confounding, and missingness
# Four details in the training data directly shape how we build features:
# 1. **Age:** survival is non-monotonic. Children (`Age <= 12`), especially boys, survived at much higher rates than young adults (`19-26`).
# 2. **Fare and tickets:** `Fare` is the total price of a group booking, not an individual fare. There are also 15 zero-fare rows in `train` (crew or complimentary tickets) with only 6.7% survival.
# 3. **Family size:** survival peaks for small families (2-4) and drops for solo travelers and large families (5+).
# 4. **Confounding and MNAR missingness:** check whether `HasCabin`, `AgeMissing`, and `Embarked` still carry signal *within* `Pclass x Sex` groups instead of just acting as proxies for class.

# %%
plot_numerical_correlations(train_df, test_df)
plt.show()

# %%
# Age density by survival + age-band survival breakdown
plot_age_survival_distribution(train_df)
plt.show()

age_band_enum = pl.Enum(
    ["Child (<=12)", "Teen (13-18)", "Young adult (19-26)", "Adult (27-40)", "Older (41+)"]
)
age_bands = (
    train_df.filter(pl.col("Age").is_not_null())
    .with_columns(
        pl.when(pl.col("Age") <= 12)
        .then(pl.lit("Child (<=12)"))
        .when(pl.col("Age") <= 18)
        .then(pl.lit("Teen (13-18)"))
        .when(pl.col("Age") <= 26)
        .then(pl.lit("Young adult (19-26)"))
        .when(pl.col("Age") <= 40)
        .then(pl.lit("Adult (27-40)"))
        .otherwise(pl.lit("Older (41+)"))
        .cast(age_band_enum)
        .alias("AgeBand")
    )
    .group_by("AgeBand")
    .agg(
        pl.len().alias("Count"),
        pl.col("Survived").mean().round(3).alias("Overall Survival"),
        pl.col("Survived").filter(pl.col("Sex") == "male").mean().round(3).alias("Male Survival"),
        pl.col("Survived")
        .filter(pl.col("Sex") == "female")
        .mean()
        .round(3)
        .alias("Female Survival"),
    )
    .sort("AgeBand")
)
render_table(
    age_bands,
    title="Survival by age band and sex",
    subtitle="Children (≤12) survived at much higher rates, especially boys",
    key_column="AgeBand",
    highlight_rows=[0],
    formats={
        "Overall Survival": "{:.1%}",
        "Male Survival": "{:.1%}",
        "Female Survival": "{:.1%}",
    },
)

# %% [markdown]
# Even though survivors and non-survivors share the same median age (`28`), children (`Age <= 12`) survived at 58.0% overall, and boys at 56.8% versus 8.8%-22.0% for older males. Young adults (`19-26`) had the lowest survival rate (33.3%). Because of this, we keep continuous `Age` alongside `AgeMissing` and an `IsChild` indicator based only on observed age (`<= 12`) or `Title == "Master"`, never on imputed ages.

# %%
# Build travel groups across train+test and extract deterministic row-level columns
def add_travel_group_features(
    train: pl.DataFrame,
    test: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Attach TicketGroupSize and connected TravelGroupId using train+test features only."""
    cols = ["PassengerId", "Pclass", "Name", "SibSp", "Parch", "Ticket", "Cabin"]
    combined = pl.concat([train.select(cols), test.select(cols)])

    ticket_counts = combined.group_by("Ticket").len().rename({"len": "TicketGroupSize"})

    # Connected components: shared Ticket U shared Cabin U same (Surname, Pclass) when Family > 1
    pids = combined["PassengerId"].to_list()
    parent = {pid: pid for pid in pids}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    buckets: dict[tuple[str, str], list[int]] = defaultdict(list)
    for pid, pc, name, sib, par, tix, cab in zip(
        combined["PassengerId"].to_list(),
        combined["Pclass"].to_list(),
        combined["Name"].to_list(),
        combined["SibSp"].to_list(),
        combined["Parch"].to_list(),
        combined["Ticket"].to_list(),
        combined["Cabin"].to_list(),
        strict=True,
    ):
        buckets[("tix", str(tix))].append(pid)
        if cab is not None:
            for c_tok in str(cab).split():
                if len(c_tok) >= 2:
                    buckets[("cab", c_tok)].append(pid)
        surname = str(name).split(",")[0].strip()
        if (sib + par) > 0:
            buckets[("sur_pc", f"{surname}_{pc}")].append(pid)

    for group_pids in buckets.values():
        if len(group_pids) > 1:
            root = group_pids[0]
            for other in group_pids[1:]:
                union(root, other)

    gid_df = pl.DataFrame({"PassengerId": pids, "TravelGroupId": [f"G{find(pid)}" for pid in pids]})

    return (
        train.join(ticket_counts, on="Ticket", how="left").join(
            gid_df, on="PassengerId", how="left"
        ),
        test.join(ticket_counts, on="Ticket", how="left").join(
            gid_df, on="PassengerId", how="left"
        ),
    )


def extract_passenger_attributes(df: pl.DataFrame) -> pl.DataFrame:
    """Extract row-level attributes without using any cross-row statistics."""
    return df.with_columns(
        pl.col("Sex")
        .replace_strict({"male": 0, "female": 1}, return_dtype=pl.Int64)
        .alias("Sex_num"),
        pl.col("Name")
        .str.split(",")
        .list.get(1)
        .str.split(".")
        .list.first()
        .str.strip_chars()
        .replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
        .alias("RawTitle"),
        pl.col("Name").str.split(",").list.first().str.strip_chars().alias("Surname"),
        (pl.col("Parch") + pl.col("SibSp") + 1).alias("Family_Size"),
        pl.col("Cabin").is_not_null().cast(pl.Int64).alias("HasCabin"),
        pl.col("Age").is_null().cast(pl.Int64).alias("AgeMissing"),
        pl.col("Cabin").fill_null("X").str.slice(0, 1).alias("Deck"),
        pl.when(pl.col("Ticket").str.contains(r"^\d+$"))
        .then(pl.lit("X"))
        .otherwise(
            pl.col("Ticket")
            .str.replace_all(r"[./]", "")
            .str.strip_chars()
            .str.split(" ")
            .list.first()
            .str.to_uppercase()
        )
        .alias("TicketPrefix"),
    )


train_full, test_full = add_travel_group_features(train_df, test_df)
train_eda = extract_passenger_attributes(train_full).with_columns(
    (pl.col("Fare") / pl.col("TicketGroupSize")).alias("FarePerPerson"),
)
frequent_titles_eda = (
    train_eda["RawTitle"].value_counts().filter(pl.col("count") >= 10)["RawTitle"].to_list()
)
train_eda = train_eda.with_columns(
    pl.when(pl.col("RawTitle").is_in(frequent_titles_eda))
    .then(pl.col("RawTitle"))
    .otherwise(pl.lit("Rare"))
    .alias("Title")
)

# Shared tickets show that Fare records the total group booking price across Train + Test
ticket_preview_cols = ["PassengerId", "Pclass", "Name", "Ticket", "Fare", "SibSp", "Parch"]
shared_ticket_preview = (
    pl.concat(
        [
            train_df.select(ticket_preview_cols).with_columns(pl.lit("train").alias("Split")),
            test_df.select(ticket_preview_cols).with_columns(pl.lit("test").alias("Split")),
        ]
    )
    .filter(pl.col("Ticket").is_in(["PC 17755", "19950"]))
    .sort("Ticket", "PassengerId")
)
render_table(
    shared_ticket_preview,
    title="Shared-ticket bookings across train and test",
    subtitle="Fare stores the combined booking price across everyone on the ticket",
    key_column="Ticket",
    wrap_columns={"Name"},
    formats={"Fare": "£{:.2f}"},
)

# %%
plot_fare_transformation(train_eda)
plt.show()

# %%
plot_survival_overview_grid(train_eda)
plt.show()

# %%
# Stratified confounding & MNAR check within Pclass x Sex strata
strat_check = (
    train_eda.group_by("Pclass", "Sex")
    .agg(
        pl.len().alias("N"),
        pl.col("Survived").filter(pl.col("HasCabin") == 1).mean().round(3).alias("Surv (HasCabin)"),
        pl.col("Survived").filter(pl.col("HasCabin") == 0).mean().round(3).alias("Surv (NoCabin)"),
        pl.col("Survived")
        .filter(pl.col("AgeMissing") == 0)
        .mean()
        .round(3)
        .alias("Surv (Age Known)"),
        pl.col("Survived")
        .filter(pl.col("AgeMissing") == 1)
        .mean()
        .round(3)
        .alias("Surv (Age Null)"),
        pl.col("Survived").filter(pl.col("Embarked") == "C").mean().round(3).alias("Surv (C)"),
        pl.col("Survived").filter(pl.col("Embarked") == "S").mean().round(3).alias("Surv (S)"),
    )
    .sort("Pclass", "Sex")
)
zero_fare_train = train_eda.filter(pl.col("Fare").fill_null(-1.0) == 0.0)
zero_fare_surv = float(zero_fare_train.select(pl.col("Survived").mean()).item())
print(
    f"Zero-fare passengers: {len(zero_fare_train)} in train "
    f"(survival = {zero_fare_surv:.1%}), "
    f"{int((test_df['Fare'].fill_null(-1.0) == 0.0).sum())} in test."
)
render_table(
    strat_check,
    title="Confounding and missingness check within Pclass \u00d7 Sex",
    subtitle="Survival rates split by HasCabin, AgeMissing, and Embarked",
    formats={
        "Surv (HasCabin)": "{:.1%}",
        "Surv (NoCabin)": "{:.1%}",
        "Surv (Age Known)": "{:.1%}",
        "Surv (Age Null)": "{:.1%}",
        "Surv (C)": "{:.1%}",
        "Surv (S)": "{:.1%}",
    },
)

# %% [markdown]
# A few patterns hold even after conditioning on class and sex:
# * `HasCabin` matters within class: among 1st-class men, having a recorded cabin nearly doubles survival (41.1% vs. 22.2%), with a similar gap in 2nd and 3rd class.
# * `AgeMissing` behaves differently across groups (MNAR): missing age corresponds to lower survival for 1st- and 3rd-class men (23.8% vs. 39.6%; 9.6% vs. 15.0%), but higher survival for 3rd-class women (59.5% vs. 46.1%, mostly unmarried passengers from Queenstown and Cherbourg). Keeping `AgeMissing` explicitly and testing native GBDT `NaN` splits lets models use this.
# * `Embarked` also holds within class: in 3rd class, Cherbourg passengers survived at roughly twice Southampton's rate (37.9% vs. 19.0%).

# %%
plot_sex_pclass_age_interaction(train_df)
plt.show()

# %% [markdown]
# The 3-way grid splits into clear-cut and uncertain groups. 1st- and 2nd-class women (96.8% and 92.1%) and boys `<=12` in 1st/2nd class (100%) almost all survived, while 2nd- and 3rd-class adult men rarely did (`<=17%`). Most of the uncertainty sits in 3rd-class women (~50%) and 1st-class adult men (~35%), which motivates `Pclass_Sex` in Step 4, the group random-intercept model in Step 6, and conformal sets in Step 6.2.

# %% [markdown]
# ## Step 4: Preprocessing and feature pipeline <a id="step4"></a>
#
# ### 4.1. Shared ticket fares
# The largest `Fare` values (£512.33 on `PC 17755`, £263.00 on `19950`) are valid group bookings shared across train and test, not data errors. Dividing `Fare` by `TicketGroupSize` fixes the skew without dropping any rows.
#
# ### 4.2. Connected travel groups (`TravelGroupId`)
# Using `Ticket` alone links 36.4% of test rows to training passengers, but families sometimes split across tickets while sharing a cabin or surname in the same class. Taking connected components over:
# $$\text{shared }\texttt{Ticket}\;\cup\;\text{shared }\texttt{Cabin}\;\cup\;\text{same }\texttt{(Surname, Pclass)}\text{ with }\texttt{Family\_Size} > 1$$
# uses no survival labels and avoids merging unrelated solo travelers with common surnames (`Smith`, `Kelly`, `Davies`).

# %%
shared_tickets = set(train_full["Ticket"].to_list()) & set(test_full["Ticket"].to_list())
shared_groups = set(train_full["TravelGroupId"].to_list()) & set(
    test_full["TravelGroupId"].to_list()
)
test_tix_overlap = int(test_full["Ticket"].is_in(list(shared_tickets)).sum())
test_grp_overlap = int(test_full["TravelGroupId"].is_in(list(shared_groups)).sum())
print(
    f"Shared Tickets between train & test:       {len(shared_tickets):3d} "
    f"({test_tix_overlap}/{len(test_full)} = {test_tix_overlap / len(test_full):.1%} of test rows)"
)
print(
    f"Shared TravelGroups between train & test:  {len(shared_groups):3d} "
    f"({test_grp_overlap}/{len(test_full)} = {test_grp_overlap / len(test_full):.1%} of test rows)"
)

# %% [markdown]
# ### 4.3. `TitanicPreprocessor`
# Everything learned from the data fits inside `fit()` on each CV training fold:
# 1. **Conditional `Fare` imputation:** median by `(Pclass, Embarked)`, falling back to `Pclass` and then global median (gives `PassengerId = 1044` £8.05 instead of £14.45).
# 2. **Per-person log fare:** `LogFarePerPerson = log1p(Fare / TicketGroupSize)`.
# 3. **Titles:** titles appearing fewer than 10 times in the training fold are grouped as `"Rare"`, then one-hot encoded with `handle_unknown="ignore"`.
# 4. **Age missingness (`impute_age`) and `IsChild`:** linear, kernel, neural, and random forest models get fold-local MICE (`IterativeImputer` clipped to `[0.42, 80.0]`). Models with native `NaN` handling (`CatBoost`, `TabICL v2`, and the GBDT MIA check) can use raw `Age` directly. `IsChild` only checks observed `Age <= 12` or `Title == "Master"`.
# 5. **Numeric scaling:** `scale_numeric=True` standardizes numeric and ordinal columns for linear, kernel, and neural models without touching binary or one-hot columns.
# 6. **Optional LOO `WCG_Survival` (`use_loo_wcg`):** kept off throughout Step 5 and only turned on in Step 6 to compare leave-one-out woman-child group encoding against mixed-effects models (`GPBoost` and our Stage-2 GLMM).

# %%
# Feature sets: name -> (numeric_cols, binary_cols, categorical_cols)
FEATURE_SETS: dict[str, tuple[list[str], list[str], list[str]]] = {
    "raw_clean": (
        ["Pclass", "__AGE__", "LogFare", "SibSp", "Parch"],
        ["Sex_num"],
        ["Embarked_clean"],
    ),
    "plus_title_family": (
        ["Pclass", "__AGE__", "LogFare", "Family_Size"],
        ["Sex_num", "IsAlone"],
        ["Embarked_clean", "Title", "FamilyGroup"],
    ),
    "plus_fare_ticket": (
        ["Pclass", "__AGE__", "LogFarePerPerson", "Family_Size", "TicketGroupSize"],
        ["Sex_num", "IsAlone"],
        ["Embarked_clean", "Title", "FamilyGroup"],
    ),
    "engineered": (
        ["Pclass", "__AGE__", "LogFarePerPerson", "Family_Size", "TicketGroupSize"],
        ["Sex_num", "HasCabin", "AgeMissing", "IsChild", "IsAlone"],
        ["Embarked_clean", "Title", "FamilyGroup", "Pclass_Sex"],
    ),
    "high_card_sparse": (
        ["Pclass", "__AGE__", "LogFarePerPerson", "Family_Size", "TicketGroupSize"],
        ["Sex_num", "HasCabin", "AgeMissing", "IsChild", "IsAlone"],
        ["Embarked_clean", "Title", "FamilyGroup", "Deck", "TicketPrefix"],
    ),
}


class TitanicPreprocessor(BaseEstimator, TransformerMixin):
    """Sklearn-compatible Polars-to-NumPy preprocessor fitted per CV fold."""

    def __init__(
        self,
        *,
        feature_set: str = "engineered",
        impute_age: bool = True,
        scale_numeric: bool = False,
        child_age_threshold: float = 12.0,
        min_title_count: int = 10,
        use_loo_wcg: bool = False,
    ) -> None:
        self.feature_set = feature_set
        self.impute_age = impute_age
        self.scale_numeric = scale_numeric
        self.child_age_threshold = child_age_threshold
        self.min_title_count = min_title_count
        self.use_loo_wcg = use_loo_wcg

    def _impute_fare_and_embarked(self, df: pl.DataFrame) -> pl.DataFrame:
        emb = df["Embarked"].fill_null(self.embarked_mode_)
        imputed_fare = [
            (
                self.fare_medians_pe_.get(
                    (pc, em), self.fare_medians_p_.get(pc, self.fare_median_global_)
                )
                if f is None or (isinstance(f, float) and np.isnan(f))
                else float(f)
            )
            for pc, em, f in zip(
                df["Pclass"].to_list(), emb.to_list(), df["Fare"].to_list(), strict=True
            )
        ]
        return df.with_columns(
            emb.alias("Embarked_clean"),
            pl.Series("Fare_clean", imputed_fare, dtype=pl.Float64),
        )

    def _map_title(self, df: pl.DataFrame) -> pl.DataFrame:
        return df.with_columns(
            pl.when(pl.col("RawTitle").is_in(self.frequent_titles_))
            .then(pl.col("RawTitle"))
            .otherwise(pl.lit("Rare"))
            .alias("Title")
        )

    def _mice_matrix(self, df: pl.DataFrame) -> np.ndarray:
        title_ohe = np.asarray(self.title_ohe_mice_.transform(df.select("Title").to_numpy()))
        num = np.column_stack(
            [
                df["Age"].to_numpy().astype(float),
                df["Pclass"].to_numpy().astype(float),
                df["Sex_num"].to_numpy().astype(float),
                np.log1p(np.maximum(df["FarePerPerson"].to_numpy().astype(float), 0.0)),
                df["Family_Size"].to_numpy().astype(float),
            ]
        )
        return np.hstack([num, title_ohe])

    def _compute_loo_wcg(self, df: pl.DataFrame) -> np.ndarray:
        """Leave-one-out woman-child survival rate (used only as a Step 6 baseline)."""
        out = np.full(len(df), 0.5, dtype=float)
        for idx, (pid, tix, sur) in enumerate(
            zip(
                df["PassengerId"].to_list(),
                df["Ticket"].to_list(),
                df["Surname"].to_list(),
                strict=True,
            )
        ):
            sub_y, sub_n = (0, 0)
            if pid in self.train_y_map_:
                yv, is_wcg = self.train_y_map_[pid]
                if is_wcg:
                    sub_y, sub_n = yv, 1
            ts, tn = self.ticket_stats_.get(str(tix), (0, 0))
            if tn - sub_n > 0:
                out[idx] = (ts - sub_y) / (tn - sub_n)
            else:
                ss, sn = self.surname_stats_.get(str(sur), (0, 0))
                if sn - sub_n > 0:
                    out[idx] = (ss - sub_y) / (sn - sub_n)
        return out

    def _select_blocks(self, df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
        if self.feature_set not in FEATURE_SETS:
            raise ValueError(f"Unknown feature_set: {self.feature_set}")

        age_col = "Age_imp" if self.impute_age else "Age_raw"
        df = df.with_columns(
            pl.col("Fare_clean").clip(lower_bound=0.0).log1p().alias("LogFare"),
            pl.col("FarePerPerson").clip(lower_bound=0.0).log1p().alias("LogFarePerPerson"),
            (
                (pl.col("Age").is_not_null() & (pl.col("Age") <= self.child_age_threshold))
                | (pl.col("Title") == "Master")
            )
            .cast(pl.Int64)
            .alias("IsChild"),
            (pl.col("Family_Size") == 1).cast(pl.Int64).alias("IsAlone"),
            pl.when(pl.col("Family_Size") == 1)
            .then(pl.lit("Solo"))
            .when(pl.col("Family_Size") <= 4)
            .then(pl.lit("Small"))
            .otherwise(pl.lit("Large"))
            .alias("FamilyGroup"),
            pl.format(
                "P{}_{}",
                pl.col("Pclass"),
                pl.col("Sex_num").replace_strict({0: "Male", 1: "Female"}, return_dtype=pl.String),
            ).alias("Pclass_Sex"),
        )
        if self.use_loo_wcg:
            df = df.with_columns(pl.Series("WCG_Survival", self._compute_loo_wcg(df)))

        raw_num, bin_cols, cat_cols = FEATURE_SETS[self.feature_set]
        num_cols = [age_col if c == "__AGE__" else c for c in raw_num]
        if self.use_loo_wcg:
            num_cols = [*num_cols, "WCG_Survival"]

        return df.select(num_cols), df.select(bin_cols), df.select(cat_cols)

    def _prepare_base(self, df: pl.DataFrame) -> pl.DataFrame:
        df = self._impute_fare_and_embarked(df)
        return df.with_columns(
            (pl.col("Fare_clean") / pl.col("TicketGroupSize")).alias("FarePerPerson")
        )

    def fit(self, X: pl.DataFrame, y: np.ndarray | pl.Series | None = None) -> TitanicPreprocessor:
        df = extract_passenger_attributes(X)
        self.embarked_mode_: str = str(df["Embarked"].drop_nulls().mode().item(0))
        self.fare_median_global_: float = float(df.select(pl.col("Fare").median()).item())
        self.fare_medians_p_: dict[int, float] = {
            int(p): float(m)
            for p, m in df.filter(pl.col("Fare").is_not_null())
            .group_by("Pclass")
            .agg(pl.col("Fare").median())
            .iter_rows()
        }
        self.fare_medians_pe_: dict[tuple[int, str], float] = {
            (int(p), str(e)): float(m)
            for p, e, m in df.filter(
                pl.col("Fare").is_not_null() & pl.col("Embarked").is_not_null()
            )
            .group_by("Pclass", "Embarked")
            .agg(pl.col("Fare").median())
            .iter_rows()
        }

        df = self._prepare_base(df)
        title_counts = df["RawTitle"].value_counts().filter(pl.col("count") >= self.min_title_count)
        self.frequent_titles_: list[str] = sorted(title_counts["RawTitle"].to_list())
        df = self._map_title(df)

        self.title_ohe_mice_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.title_ohe_mice_.fit(df.select("Title").to_numpy())
        self.mice_ = IterativeImputer(random_state=0, max_iter=20)
        age_imp = np.clip(self.mice_.fit_transform(self._mice_matrix(df))[:, 0], 0.42, 80.0)
        age_raw = df["Age"].to_numpy().astype(float)
        df = df.with_columns(pl.Series("Age_imp", age_imp), pl.Series("Age_raw", age_raw))

        self.ticket_stats_: dict[str, tuple[int, int]] = {}
        self.surname_stats_: dict[str, tuple[int, int]] = {}
        self.train_y_map_: dict[int, tuple[int, bool]] = {}
        if self.use_loo_wcg and y is not None:
            df_y = df.with_columns(pl.Series("_y", np.asarray(y, dtype=int)))
            wcg = df_y.filter((pl.col("Sex_num") == 1) | (pl.col("Title") == "Master"))
            for tix, s, n in wcg.group_by("Ticket").agg(pl.col("_y").sum(), pl.len()).iter_rows():
                self.ticket_stats_[str(tix)] = (int(s), int(n))
            for sur, s, n in wcg.group_by("Surname").agg(pl.col("_y").sum(), pl.len()).iter_rows():
                self.surname_stats_[str(sur)] = (int(s), int(n))
            self.train_y_map_ = {
                int(pid): (int(yv), bool(sx == 1 or ti == "Master"))
                for pid, yv, sx, ti in df_y.select(
                    "PassengerId", "_y", "Sex_num", "Title"
                ).iter_rows()
            }

        num_df, bin_df, cat_df = self._select_blocks(df)
        self.num_cols_: list[str] = list(num_df.columns)
        self.bin_cols_: list[str] = list(bin_df.columns)
        self.cat_cols_: list[str] = list(cat_df.columns)

        self.cat_ohe_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.cat_ohe_.fit(cat_df.to_numpy())
        self.cat_names_: list[str] = [
            str(name) for name in self.cat_ohe_.get_feature_names_out(self.cat_cols_)
        ]

        self.scaler_: StandardScaler | None = (
            StandardScaler().fit(num_df.to_numpy().astype(float)) if self.scale_numeric else None
        )
        self.feature_names_out_ = np.array(
            [*self.num_cols_, *self.bin_cols_, *self.cat_names_], dtype=object
        )
        return self

    def transform(self, X: pl.DataFrame) -> np.ndarray:
        df = self._map_title(self._prepare_base(extract_passenger_attributes(X)))
        age_imp = np.clip(self.mice_.transform(self._mice_matrix(df))[:, 0], 0.42, 80.0)
        age_raw = df["Age"].to_numpy().astype(float)
        df = df.with_columns(pl.Series("Age_imp", age_imp), pl.Series("Age_raw", age_raw))

        num_df, bin_df, cat_df = self._select_blocks(df)
        num_arr = num_df.to_numpy().astype(float)
        if self.scaler_ is not None:
            num_arr = self.scaler_.transform(num_arr)
        cat_arr = np.asarray(self.cat_ohe_.transform(cat_df.to_numpy()))
        return np.hstack([num_arr, bin_df.to_numpy().astype(float), cat_arr])

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return self.feature_names_out_


# %%
# Quick check on output shapes, imputed Fare, and feature lists
X_raw = train_full.drop("Survived")
y_raw = train_full["Survived"].to_numpy()
X_test_raw = test_full
travel_groups = train_full["TravelGroupId"].to_numpy()

sample_prep = TitanicPreprocessor(feature_set="engineered", impute_age=True).fit(X_raw, y_raw)
X_transformed = sample_prep.transform(X_raw)
X_test_transformed = sample_prep.transform(X_test_raw)

p3_s_fare = sample_prep.fare_medians_pe_[(3, "S")]
print(
    f"Engineered matrix shapes: train={X_transformed.shape}, test={X_test_transformed.shape} | "
    f"Conditional Fare median (Pclass=3, Embarked=S): £{p3_s_fare:.2f}"
)
print(f"  Numeric ({len(sample_prep.num_cols_)}):  {', '.join(sample_prep.num_cols_)}")
print(f"  Binary  ({len(sample_prep.bin_cols_)}):  {', '.join(sample_prep.bin_cols_)}")
print(f"  One-Hot ({len(sample_prep.cat_names_)}): {', '.join(sample_prep.cat_names_)}")

# %% [markdown]
# ## Step 5: Model comparison, ablations, and nested CV <a id="step5"></a>
#
# ### 5.1. Baseline CV across 8 models
# We compare 8 models across five model families:
# * **Linear:** `Logistic Regression` (L2 regularized, scaled numerics).
# * **Kernel:** `Calibrated SVC` (`SVC(kernel="rbf")` with 5-fold temperature scaling, which uses one parameter and avoids Platt/isotonic overfitting on small datasets).
# * **Neural:** `RealMLP` (`RealMLP_TD_Classifier`, Holzmüller et al., NeurIPS 2024), a pre-tuned tabular MLP with internal 3-fold bagging.
# * **Trees:** `Random Forest`, `XGBoost`, `LightGBM`, and `CatBoost` (using native `NaN` splits for `CatBoost`).
# * **Tabular foundation model:** `TabICL v2` (`TabICLClassifier`, Qu et al., 2025/2026), an open-weight pretrained transformer doing in-context inference in a single forward pass with no hyperparameter tuning and native `NaN` support.
#
# Each model runs under two CV schemes:
# 1. `RepeatedStratifiedKFold(5x5 = 25 folds)` to match the shared-group test split while reducing split noise.
# 2. `StratifiedGroupKFold(5 folds, groups=TravelGroupId)` with zero group overlap between train and validation folds, measuring generalization to unseen families.

# %%
@dataclass(frozen=True)
class ModelSpec:
    """Model setup, preprocessing flags, and optional GridSearchCV grid."""

    name: str
    slug: str
    family: str
    scale_numeric: bool
    impute_age: bool
    make_estimator: Callable[[], Any]
    param_grid: dict[str, list[Any]] | None
    n_jobs_cv: int = -1


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        name="Logistic Regression",
        slug="lr",
        family="Linear",
        scale_numeric=True,
        impute_age=True,
        make_estimator=lambda: LogisticRegression(max_iter=1000, C=1.0),
        param_grid={"clf__C": [0.1, 0.5, 1.0, 3.0]},
    ),
    ModelSpec(
        name="Calibrated SVC",
        slug="svc",
        family="Kernel",
        scale_numeric=True,
        impute_age=True,
        make_estimator=lambda: CalibratedClassifierCV(
            SVC(C=1.0, kernel="rbf"), method="temperature", cv=5, ensemble=False
        ),
        param_grid={
            "clf__estimator__C": [0.5, 1.0, 3.0],
            "clf__estimator__gamma": ["scale", 0.05],
        },
    ),
    ModelSpec(
        name="RealMLP",
        slug="realmlp",
        family="Neural",
        scale_numeric=True,
        impute_age=True,
        make_estimator=lambda: RealMLP_TD_Classifier(
            device="cpu", n_cv=3, n_refit=0, n_epochs=64, random_state=0, n_threads=4
        ),
        param_grid=None,
        n_jobs_cv=1,
    ),
    ModelSpec(
        name="Random Forest",
        slug="rf",
        family="Tree",
        scale_numeric=False,
        impute_age=True,
        make_estimator=lambda: RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=2, random_state=0, n_jobs=1
        ),
        param_grid={"clf__max_depth": [6, 8, None], "clf__min_samples_leaf": [1, 2, 4]},
    ),
    ModelSpec(
        name="XGBoost",
        slug="xgb",
        family="Tree",
        scale_numeric=False,
        impute_age=True,
        make_estimator=lambda: XGBClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=0,
            eval_metric="logloss",
            n_jobs=1,
        ),
        param_grid={
            "clf__max_depth": [3, 5],
            "clf__learning_rate": [0.03, 0.05],
            "clf__min_child_weight": [2, 5],
        },
    ),
    ModelSpec(
        name="LightGBM",
        slug="lgb",
        family="Tree",
        scale_numeric=False,
        impute_age=True,
        make_estimator=lambda: lgb.LGBMClassifier(
            n_estimators=150,
            num_leaves=15,
            learning_rate=0.05,
            min_child_samples=15,
            subsample=0.8,
            colsample_bytree=0.8,
            verbosity=-1,
            random_state=0,
            n_jobs=1,
        ),
        param_grid={
            "clf__num_leaves": [7, 15],
            "clf__learning_rate": [0.03, 0.05],
            "clf__min_child_samples": [15, 25],
        },
    ),
    ModelSpec(
        name="CatBoost",
        slug="cat",
        family="Tree",
        scale_numeric=False,
        impute_age=False,
        make_estimator=lambda: CatBoostClassifier(
            iterations=200,
            depth=5,
            learning_rate=0.05,
            logging_level="Silent",
            random_seed=0,
            allow_writing_files=False,
            thread_count=1,
        ),
        param_grid={
            "clf__depth": [4, 6],
            "clf__learning_rate": [0.03, 0.05],
            "clf__l2_leaf_reg": [3, 7],
        },
    ),
    ModelSpec(
        name="TabICL v2",
        slug="tabicl",
        family="Foundation",
        scale_numeric=False,
        impute_age=False,
        make_estimator=lambda: TabICLClassifier(
            n_estimators=8, device=TABICL_DEVICE, random_state=0
        ),
        param_grid=None,
        n_jobs_cv=1,
    ),
)

MODEL_FAMILIES: dict[str, str] = {spec.name: spec.family for spec in MODEL_SPECS}


def build_pipeline(
    spec: ModelSpec,
    *,
    feature_set: str = "engineered",
    impute_age: bool | None = None,
    use_loo_wcg: bool = False,
) -> Pipeline:
    """Build a preprocessing + estimator pipeline for a ModelSpec."""
    return Pipeline(
        [
            (
                "prep",
                TitanicPreprocessor(
                    feature_set=feature_set,
                    impute_age=spec.impute_age if impute_age is None else impute_age,
                    scale_numeric=spec.scale_numeric,
                    use_loo_wcg=use_loo_wcg,
                ),
            ),
            ("clf", spec.make_estimator()),
        ]
    )


# %%
rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
sgkf = StratifiedGroupKFold(n_splits=5)

baseline_rows = []

for spec in MODEL_SPECS:
    pipe = build_pipeline(spec, feature_set="engineered")
    rskf_res = cross_validate(
        pipe,
        X_raw,
        y_raw,
        cv=rskf,
        scoring=["accuracy", "roc_auc", "neg_brier_score"],
        return_train_score=True,
        n_jobs=spec.n_jobs_cv,
    )
    sgkf_res = cross_validate(
        pipe,
        X_raw,
        y_raw,
        cv=sgkf,
        groups=travel_groups,
        scoring=["accuracy", "neg_brier_score"],
        n_jobs=spec.n_jobs_cv,
    )
    baseline_rows.append(
        {
            "Model": spec.name,
            "Family": spec.family,
            "Train Acc": round(float(rskf_res["train_accuracy"].mean()), 4),
            "RSKF Acc": round(float(rskf_res["test_accuracy"].mean()), 4),
            "RSKF SD": round(float(rskf_res["test_accuracy"].std()), 4),
            "RSKF AUC": round(float(rskf_res["test_roc_auc"].mean()), 4),
            "RSKF Brier": round(float(-rskf_res["test_neg_brier_score"].mean()), 4),
            "SGKF Acc": round(float(sgkf_res["test_accuracy"].mean()), 4),
            "SGKF Brier": round(float(-sgkf_res["test_neg_brier_score"].mean()), 4),
            "Fit (s)": round(float(rskf_res["fit_time"].mean()), 2),
        }
    )

baseline_df = pl.DataFrame(baseline_rows).sort("RSKF Brier")
render_table(
    baseline_df,
    title="Baseline cross-validation (8 models, 5 families)",
    subtitle="Sorted by 5\u00d75 RSKF Brier score (lower is better)",
    key_column="Model",
    highlight_rows=[0],
    badge_columns={"Family": family_badge_styles()},
    formats={
        "Train Acc": "{:.1%}",
        "RSKF Acc": "{:.1%}",
        "RSKF SD": "±{:.1%}",
        "RSKF AUC": "{:.4f}",
        "RSKF Brier": "{:.4f}",
        "SGKF Acc": "{:.1%}",
        "SGKF Brier": "{:.4f}",
        "Fit (s)": "{:.2f}",
    },
)

# %%
plot_baseline_cv_comparison(baseline_df, MODEL_FAMILIES)
plt.show()

# %% [markdown]
# All five model families cluster between 82.6% and 83.7% on 5x5 RSKF accuracy. `TabICL v2` gets the lowest RSKF Brier score (`0.1207`) and the highest unseen-group accuracy (`SGKF = 84.1%`, `Brier = 0.1247`) without any tuning, consistent with TabArena's results on small datasets ($N < 1{,}000$). `RealMLP` (`83.0%` RSKF, `0.1247` Brier) sits right in the middle of the pack.
#
# ### 5.2. Feature and missingness (MIA vs. MICE) ablations
# Using the same 5x5 `RepeatedStratifiedKFold`, we check two preprocessing choices:
# 1. Adding feature blocks step by step (`raw_clean` → `+ Title & Family` → `+ FarePerPerson & TicketSize` → `engineered` → `+ Sparse Deck & TicketPrefix`), with a Bayesian correlated $t$-test (`ROPE = ±0.5 pp`) comparing `engineered` against `raw_clean`.
# 2. Passing raw `NaN` ages directly to GBDTs (MIA) versus MICE imputation across `XGBoost`, `LightGBM`, and `CatBoost`.

# %%
ablation_sets = [
    ("1. Raw clean", "raw_clean"),
    ("2. + Title & Family", "plus_title_family"),
    ("3. + FarePerPerson & TicketSize", "plus_fare_ticket"),
    ("4. Engineered (compact)", "engineered"),
    ("5. + Sparse Deck & TicketPrefix", "high_card_sparse"),
]
ablation_models = [
    "Logistic Regression",
    "Calibrated SVC",
    "Random Forest",
    "XGBoost",
    "CatBoost",
]
specs_by_name = {spec.name: spec for spec in MODEL_SPECS}

ablation_rows = []
ablation_fold_acc: dict[tuple[str, str], np.ndarray] = {}
for label, fset in ablation_sets:
    row: dict[str, Any] = {"Feature Set": label}
    accs = []
    for m_name in ablation_models:
        spec = specs_by_name[m_name]
        pipe = build_pipeline(spec, feature_set=fset)
        res = cross_validate(pipe, X_raw, y_raw, cv=rskf, scoring="accuracy", n_jobs=spec.n_jobs_cv)
        scores = np.asarray(res["test_score"], dtype=float)
        ablation_fold_acc[(fset, m_name)] = scores
        acc = float(scores.mean())
        row[m_name] = round(acc, 4)
        accs.append(acc)
    row["Mean Acc"] = round(float(np.mean(accs)), 4)
    ablation_rows.append(row)

ablation_df = pl.DataFrame(ablation_rows)

# Bayesian correlated t-test (Benavoli et al., JMLR 2017): engineered vs. raw_clean
mean_eng_folds = np.mean([ablation_fold_acc[("engineered", m)] for m in ablation_models], axis=0)
mean_raw_folds = np.mean([ablation_fold_acc[("raw_clean", m)] for m in ablation_models], axis=0)
bt_feat = bayesian_correlated_ttest(mean_eng_folds, mean_raw_folds, n_splits=5, rope=0.005)
print(
    f"Bayesian correlated t-test (Engineered vs. Raw clean, ROPE=±0.5 pp): "
    f"ΔAcc = {bt_feat['mean_diff']:+.2%} | "
    f"P(Engineered > Raw) = {bt_feat['p_a_better']:.1%}, "
    f"P(ROPE) = {bt_feat['p_rope']:.1%}, P(Raw > Engineered) = {bt_feat['p_b_better']:.1%}"
)
render_table(
    ablation_df,
    title="Feature-block ablation (5\u00d75 RSKF accuracy)",
    subtitle="Compact engineered features give the highest 5-model mean (+0.99 pp over raw clean)",
    key_column="Feature Set",
    highlight_rows=[3],
    formats={col: "{:.1%}" for col in [*ablation_models, "Mean Acc"]},
)

# %%
plot_ablation_progression(ablation_df, ablation_models)
plt.show()

# %%
# Native GBDT Missing-Incorporated-in-Attributes (MIA, raw NaN) vs. Linear MICE ablation
mia_rows = []
for m_name in ("XGBoost", "LightGBM", "CatBoost"):
    spec = specs_by_name[m_name]
    mice_res = cross_validate(
        build_pipeline(spec, feature_set="engineered", impute_age=True),
        X_raw,
        y_raw,
        cv=rskf,
        scoring=["accuracy", "neg_brier_score"],
        n_jobs=-1,
    )
    mia_res = cross_validate(
        build_pipeline(spec, feature_set="engineered", impute_age=False),
        X_raw,
        y_raw,
        cv=rskf,
        scoring=["accuracy", "neg_brier_score"],
        n_jobs=-1,
    )
    mia_rows.append(
        {
            "GBDT": m_name,
            "MICE Acc": round(float(mice_res["test_accuracy"].mean()), 4),
            "Native MIA Acc": round(float(mia_res["test_accuracy"].mean()), 4),
            "Acc Delta (MIA-MICE)": round(
                float(mia_res["test_accuracy"].mean() - mice_res["test_accuracy"].mean()), 4
            ),
            "MICE Brier": round(float(-mice_res["test_neg_brier_score"].mean()), 4),
            "Native MIA Brier": round(float(-mia_res["test_neg_brier_score"].mean()), 4),
        }
    )
render_table(
    pl.DataFrame(mia_rows),
    title="Native GBDT NaN handling (MIA) vs. MICE imputation",
    subtitle="5\u00d75 RSKF accuracy and Brier score",
    key_column="GBDT",
    highlight_rows=[2],
    formats={
        "MICE Acc": "{:.1%}",
        "Native MIA Acc": "{:.1%}",
        "Acc Delta (MIA-MICE)": "{:+.2%}",
        "MICE Brier": "{:.4f}",
        "Native MIA Brier": "{:.4f}",
    },
)

# %% [markdown]
# The compact `engineered` set improves 5-model mean accuracy by +0.99 pp over `raw_clean` (`83.15%` vs. `82.16%`; the Bayesian correlated $t$-test gives an 82.2% chance of exceeding the +0.5 pp ROPE and a 0.4% chance of `raw_clean` winning). Adding sparse `Deck` and `TicketPrefix` dummies pulls the mean back down to `82.92%`.
#
# For missing `Age`, `CatBoost` gains +0.47 pp with native `NaN` handling (`83.46%` vs. `82.99%`, Brier `0.1219`), while `XGBoost` does slightly better with MICE (`83.70%` vs. `83.57%`, Brier `0.1211` vs. `0.1218`) and `LightGBM` is essentially flat (`83.39%` vs. `83.43%`), likely because ~140 missing-age rows per fold leave thin leaf support for learned default directions. `MODEL_SPECS` reflects this split.
#
# ### 5.3. Repeated nested CV (3x5), Brier tuning, and Greedy Ensemble Selection
# Tuning hyperparameters on 0-1 accuracy over ~570-row inner folds optimizes a coarse step function and ignores probability calibration. Here we:
# 1. Run 3x5 repeated nested CV across all 8 models, tuning the 6 classical models on `neg_brier_score` while keeping `TabICL v2` and `RealMLP` untuned, and compare hard voting, soft voting, logit stacking, and Caruana Greedy Ensemble Selection (GES) fit on inner OOF Brier score.
# 2. Re-run the 6 tunable models with `accuracy` HPO on the exact same outer folds to check the trade-off directly.

# %%
# 31-point Gauss-Hermite hierarchical group GLMM (used in Step 5.3 and Step 6)
_GH_X, _GH_W = hermgauss(31)
_LOG_GH_W = np.log(_GH_W / np.sqrt(np.pi))


class HierarchicalGroupGLMM:
    """Random-intercept GLMM on Stage-1 ensemble logits using 31-point Gauss-Hermite quadrature.

    Model: logit P(y_i = 1 | x_i, u_{g(i)}) = logit(p_ind(x_i)) + u_{g(i)},  u_g ~ N(0, tau^2).
    Fits tau per fold by minimizing leave-one-out LogLoss on multi-member groups (|g| >= 2).
    Unseen groups receive u_g = 0, so SGKF predictions are unchanged.
    """

    def __init__(self, *, prior_reg: float = 0.02) -> None:
        self.prior_reg = prior_reg
        self.tau_: float = 1.0
        self.post_u_: dict[str, float] = {}

    def fit(
        self,
        p_ind_oof: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray,
    ) -> HierarchicalGroupGLMM:
        eta = logit(np.clip(np.asarray(p_ind_oof, dtype=float), 1e-4, 1.0 - 1e-4))
        y_arr = np.asarray(y, dtype=float)
        by_grp: dict[str, list[int]] = defaultdict(list)
        for idx, g in enumerate(groups):
            by_grp[str(g)].append(idx)
        all_groups = [(g, np.array(idxs, dtype=int)) for g, idxs in by_grp.items()]
        ml_groups = [(g, idxs) for g, idxs in all_groups if len(idxs) >= 2]

        if not ml_groups:
            self.tau_ = 0.0
            self.post_u_ = {}
            return self

        def loo_logloss(log_tau: float) -> float:
            tau = float(np.exp(log_tau))
            u_grid = np.sqrt(2.0) * tau * _GH_X
            total = 0.0
            for _, idxs in ml_groups:
                eg, yg = eta[idxs], y_arr[idxs]
                z = eg[:, None] + u_grid[None, :]
                ll_ind = yg[:, None] * z - np.logaddexp(0.0, z)
                ll_loo = np.sum(ll_ind, axis=0)[None, :] - ll_ind
                lw = _LOG_GH_W[None, :] + ll_loo
                w_q = np.exp(lw - logsumexp(lw, axis=1, keepdims=True))
                u_hat = np.sum(w_q * u_grid[None, :], axis=1)
                pz = eg + u_hat
                total += float(np.sum(np.logaddexp(0.0, pz) - yg * pz))
            return total + self.prior_reg * (tau / 3.0) ** 2

        opt = minimize_scalar(loo_logloss, bounds=(-1.5, 1.8), method="bounded")
        self.tau_ = float(np.exp(opt.x))
        u_grid = np.sqrt(2.0) * self.tau_ * _GH_X

        self.post_u_ = {}
        for g, idxs in all_groups:
            eg, yg = eta[idxs], y_arr[idxs]
            z = eg[:, None] + u_grid[None, :]
            ll_q = np.sum(yg[:, None] * z - np.logaddexp(0.0, z), axis=0)
            lw = _LOG_GH_W + ll_q
            w_q = np.exp(lw - logsumexp(lw))
            self.post_u_[g] = float(np.sum(w_q * u_grid))
        return self

    def predict_proba(self, p_ind: np.ndarray, groups: np.ndarray) -> np.ndarray:
        eta = logit(np.clip(np.asarray(p_ind, dtype=float), 1e-4, 1.0 - 1e-4))
        shifts = np.array([self.post_u_.get(str(g), 0.0) for g in groups], dtype=float)
        return np.asarray(expit(eta + shifts), dtype=float)


def _fit_inner_oof(
    spec: ModelSpec,
    fitted_outer: Pipeline,
    X_tr: pl.DataFrame,
    y_tr: np.ndarray,
    inner_cv: StratifiedKFold,
) -> np.ndarray:
    """Compute inner OOF probabilities for GES weighting and Stage-2 GLMM fitting."""
    oof = np.zeros(len(y_tr), dtype=float)
    for itr, iva in inner_cv.split(X_tr, y_tr):
        if spec.slug == "tabicl":
            est = Pipeline(
                [
                    ("prep", TitanicPreprocessor(impute_age=False, scale_numeric=False)),
                    ("clf", TabICLClassifier(n_estimators=4, device=TABICL_DEVICE, random_state=0)),
                ]
            )
        elif spec.slug == "realmlp":
            est = Pipeline(
                [
                    ("prep", TitanicPreprocessor(impute_age=True, scale_numeric=True)),
                    (
                        "clf",
                        RealMLP_TD_Classifier(
                            device="cpu",
                            n_cv=1,
                            val_fraction=0.2,
                            n_epochs=64,
                            random_state=0,
                            n_threads=4,
                        ),
                    ),
                ]
            )
        else:
            est = clone(fitted_outer)
        est.fit(X_tr[itr], y_tr[itr])
        oof[iva] = np.asarray(est.predict_proba(X_tr[iva]))[:, 1]
    return oof


def run_repeated_nested_cv(
    X: pl.DataFrame,
    y: np.ndarray,
    *,
    outer_cv: Any,
    groups: np.ndarray | None = None,
    collect_first_repeat_models: bool = False,
) -> dict[str, Any]:
    """Run repeated nested CV for all 8 models, Stage-1 ensembles, and Stage-2 GLMM."""
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    base_names = [spec.name for spec in MODEL_SPECS]
    ens_names = [
        "Hard Voting",
        "Soft Voting",
        "Logit Stacking",
        "GES (Inductive)",
        "Stage-2 Hierarchical GLMM",
    ]
    all_names = [*base_names, *ens_names]

    fold_acc: dict[str, list[float]] = {n: [] for n in all_names}
    fold_auc: dict[str, list[float]] = {n: [] for n in all_names}
    fold_brier: dict[str, list[float]] = {n: [] for n in all_names}
    fold_ll: dict[str, list[float]] = {n: [] for n in all_names}

    # Averaged OOF probabilities across repeats (for diagnostics and conformal prediction)
    oof_prob_sum: dict[str, np.ndarray] = {n: np.zeros(len(y), dtype=float) for n in all_names}
    oof_counts = np.zeros(len(y), dtype=float)
    ges_weights_list: list[np.ndarray] = []
    tau_list: list[float] = []
    first_repeat_folds: list[tuple[np.ndarray, list[Pipeline], np.ndarray]] = []

    t0 = time.perf_counter()
    for fold_idx, (tr_idx, va_idx) in enumerate(outer_cv.split(X, y, groups)):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va, y_va = X[va_idx], y[va_idx]

        inner_oofs: list[np.ndarray] = []
        outer_probs: list[np.ndarray] = []
        outer_models: list[Pipeline] = []

        for spec in MODEL_SPECS:
            pipe = build_pipeline(spec, feature_set="engineered")
            if spec.param_grid is not None:
                gs = GridSearchCV(
                    pipe, spec.param_grid, cv=inner_cv, scoring="neg_brier_score", n_jobs=-1
                )
                gs.fit(X_tr, y_tr)
                best_est = gs.best_estimator_
            else:
                best_est = pipe.fit(X_tr, y_tr)

            p_va = np.asarray(best_est.predict_proba(X_va))[:, 1]
            outer_probs.append(p_va)
            outer_models.append(best_est)
            inner_oofs.append(_fit_inner_oof(spec, best_est, X_tr, y_tr, inner_cv))

            fold_acc[spec.name].append(float(accuracy_score(y_va, p_va >= 0.5)))
            fold_auc[spec.name].append(float(roc_auc_score(y_va, p_va)))
            fold_brier[spec.name].append(float(brier_score_loss(y_va, p_va)))
            fold_ll[spec.name].append(float(log_loss(y_va, np.clip(p_va, 1e-6, 1.0 - 1e-6))))
            oof_prob_sum[spec.name][va_idx] += p_va

        P_in = np.column_stack(inner_oofs)
        P_out = np.column_stack(outer_probs)

        # 1. Hard Voting
        p_hard = (np.mean(P_out >= 0.5, axis=1) >= 0.5).astype(float)
        fold_acc["Hard Voting"].append(float(accuracy_score(y_va, p_hard >= 0.5)))
        oof_prob_sum["Hard Voting"][va_idx] += p_hard

        # 2. Uniform Soft Voting
        p_soft = P_out.mean(axis=1)
        fold_acc["Soft Voting"].append(float(accuracy_score(y_va, p_soft >= 0.5)))
        fold_auc["Soft Voting"].append(float(roc_auc_score(y_va, p_soft)))
        fold_brier["Soft Voting"].append(float(brier_score_loss(y_va, p_soft)))
        fold_ll["Soft Voting"].append(float(log_loss(y_va, np.clip(p_soft, 1e-6, 1.0 - 1e-6))))
        oof_prob_sum["Soft Voting"][va_idx] += p_soft

        # 3. Logit-space Stacking
        meta = LogisticRegression(C=0.5, max_iter=1000).fit(
            logit(np.clip(P_in, 1e-4, 1.0 - 1e-4)), y_tr
        )
        p_stack = np.asarray(meta.predict_proba(logit(np.clip(P_out, 1e-4, 1.0 - 1e-4))))[:, 1]
        fold_acc["Logit Stacking"].append(float(accuracy_score(y_va, p_stack >= 0.5)))
        fold_auc["Logit Stacking"].append(float(roc_auc_score(y_va, p_stack)))
        fold_brier["Logit Stacking"].append(float(brier_score_loss(y_va, p_stack)))
        fold_ll["Logit Stacking"].append(float(log_loss(y_va, np.clip(p_stack, 1e-6, 1.0 - 1e-6))))
        oof_prob_sum["Logit Stacking"][va_idx] += p_stack

        # 4. Caruana Greedy Ensemble Selection (GES) optimizing inner OOF Brier
        w_ges = greedy_ensemble_weights(P_in, y_tr, n_iters=50)
        ges_weights_list.append(w_ges)
        p_ges_in = P_in @ w_ges
        p_ges_out = P_out @ w_ges
        fold_acc["GES (Inductive)"].append(float(accuracy_score(y_va, p_ges_out >= 0.5)))
        fold_auc["GES (Inductive)"].append(float(roc_auc_score(y_va, p_ges_out)))
        fold_brier["GES (Inductive)"].append(float(brier_score_loss(y_va, p_ges_out)))
        fold_ll["GES (Inductive)"].append(
            float(log_loss(y_va, np.clip(p_ges_out, 1e-6, 1.0 - 1e-6)))
        )
        oof_prob_sum["GES (Inductive)"][va_idx] += p_ges_out

        # 5. Stage-2 Exact 31-pt GHQ Hierarchical Group GLMM on Stage-1 GES logits
        glmm = HierarchicalGroupGLMM().fit(p_ges_in, y_tr, X_tr["TravelGroupId"].to_numpy())
        tau_list.append(glmm.tau_)
        p_glmm = glmm.predict_proba(p_ges_out, X_va["TravelGroupId"].to_numpy())
        fold_acc["Stage-2 Hierarchical GLMM"].append(float(accuracy_score(y_va, p_glmm >= 0.5)))
        fold_auc["Stage-2 Hierarchical GLMM"].append(float(roc_auc_score(y_va, p_glmm)))
        fold_brier["Stage-2 Hierarchical GLMM"].append(float(brier_score_loss(y_va, p_glmm)))
        fold_ll["Stage-2 Hierarchical GLMM"].append(
            float(log_loss(y_va, np.clip(p_glmm, 1e-6, 1.0 - 1e-6)))
        )
        oof_prob_sum["Stage-2 Hierarchical GLMM"][va_idx] += p_glmm

        oof_counts[va_idx] += 1.0
        if collect_first_repeat_models and fold_idx < 5:
            first_repeat_folds.append((va_idx, outer_models, w_ges))

    elapsed = time.perf_counter() - t0
    oof_probs = {n: oof_prob_sum[n] / np.maximum(oof_counts, 1.0) for n in all_names}
    rows = []
    for name in all_names:
        is_hard = name == "Hard Voting"
        rows.append(
            {
                "Model": name,
                "Nested Acc": round(float(np.mean(fold_acc[name])), 4),
                "Acc SD": round(float(np.std(fold_acc[name])), 4),
                "Nested AUC": None if is_hard else round(float(np.mean(fold_auc[name])), 4),
                "Nested Brier": None if is_hard else round(float(np.mean(fold_brier[name])), 4),
                "Nested LogLoss": None if is_hard else round(float(np.mean(fold_ll[name])), 4),
            }
        )
    summary = pl.DataFrame(rows).sort("Nested Brier", nulls_last=True)
    return {
        "summary": summary,
        "fold_acc": {k: np.asarray(v) for k, v in fold_acc.items()},
        "fold_brier": {k: np.asarray(v) for k, v in fold_brier.items()},
        "oof_probs": oof_probs,
        "ges_weights": np.mean(ges_weights_list, axis=0),
        "mean_tau": float(np.mean(tau_list)),
        "first_repeat_folds": first_repeat_folds,
        "elapsed": elapsed,
    }


nested_rskf = run_repeated_nested_cv(
    X_raw,
    y_raw,
    outer_cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=0),
    collect_first_repeat_models=True,
)
print(
    f"Repeated Nested CV (3x5 outer x 5 inner) completed in {nested_rskf['elapsed']:.1f}s | "
    f"Mean Stage-2 tau = {nested_rskf['mean_tau']:.2f} (tau^2 = {nested_rskf['mean_tau'] ** 2:.2f})"
)
ges_w_df = pl.DataFrame(
    {
        "Model": [s.name for s in MODEL_SPECS],
        "Family": [s.family for s in MODEL_SPECS],
        "Mean GES Weight": [round(float(w), 3) for w in nested_rskf["ges_weights"]],
    }
).sort("Mean GES Weight", descending=True)
display(
    render_table(
        ges_w_df,
        title="Greedy Ensemble Selection (GES) weights",
        subtitle="Mean weights across 15 outer folds (3\u00d75 repeated nested CV)",
        key_column="Model",
        highlight_rows=[0],
        badge_columns={"Family": family_badge_styles()},
        formats={"Mean GES Weight": "{:.1%}"},
    )
)
stage1_summary = nested_rskf["summary"].filter(pl.col("Model") != "Stage-2 Hierarchical GLMM")
ges_idx = stage1_summary["Model"].to_list().index("GES (Inductive)")
render_table(
    stage1_summary,
    title="Stage-1 repeated nested CV (3\u00d75 outer \u00d7 5 inner)",
    subtitle="Sorted by nested Brier score; classical models tuned on neg_brier_score",
    key_column="Model",
    highlight_rows=sorted({0, ges_idx}),
    formats={
        "Nested Acc": "{:.1%}",
        "Acc SD": "±{:.1%}",
        "Nested AUC": "{:.4f}",
        "Nested Brier": "{:.4f}",
        "Nested LogLoss": "{:.4f}",
    },
)

# %%
# Direct HPO objective check on the same 3x5 folds (reuses Brier-HPO metrics from nested_rskf)
tunable_specs = tuple(spec for spec in MODEL_SPECS if spec.param_grid is not None)
hpo_outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=0)
hpo_inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

hpo_cmp_rows = []
for spec in tunable_specs:
    acc_hpo_accs, acc_hpo_briers = [], []
    for tr_idx, va_idx in hpo_outer.split(X_raw, y_raw):
        pipe = build_pipeline(spec, feature_set="engineered")
        gs = GridSearchCV(pipe, spec.param_grid or {}, cv=hpo_inner, scoring="accuracy", n_jobs=-1)
        gs.fit(X_raw[tr_idx], y_raw[tr_idx])
        p_va = np.asarray(gs.best_estimator_.predict_proba(X_raw[va_idx]))[:, 1]
        acc_hpo_accs.append(float(accuracy_score(y_raw[va_idx], p_va >= 0.5)))
        acc_hpo_briers.append(float(brier_score_loss(y_raw[va_idx], p_va)))
    hpo_cmp_rows.append(
        {
            "Model": spec.name,
            "Acc-HPO Acc": round(float(np.mean(acc_hpo_accs)), 4),
            "Brier-HPO Acc": round(float(np.mean(nested_rskf["fold_acc"][spec.name])), 4),
            "Acc-HPO Brier": round(float(np.mean(acc_hpo_briers)), 4),
            "Brier-HPO Brier": round(float(np.mean(nested_rskf["fold_brier"][spec.name])), 4),
        }
    )

hpo_cmp_df = pl.DataFrame(hpo_cmp_rows)
acc_hpo_a = float(hpo_cmp_df.select(pl.col("Acc-HPO Acc").mean()).item())
acc_hpo_b = float(hpo_cmp_df.select(pl.col("Acc-HPO Brier").mean()).item())
br_hpo_a = float(hpo_cmp_df.select(pl.col("Brier-HPO Acc").mean()).item())
br_hpo_b = float(hpo_cmp_df.select(pl.col("Brier-HPO Brier").mean()).item())
print(
    f"Mean across 6 tunable models | "
    f"Acc-HPO: Acc={acc_hpo_a:.4f}, Brier={acc_hpo_b:.4f} | "
    f"Brier-HPO: Acc={br_hpo_a:.4f}, Brier={br_hpo_b:.4f}"
)
render_table(
    hpo_cmp_df,
    title="Inner HPO metric check: accuracy vs. Brier score",
    subtitle="Same 3\u00d75 outer folds across the 6 tunable models",
    key_column="Model",
    formats={
        "Acc-HPO Acc": "{:.1%}",
        "Brier-HPO Acc": "{:.1%}",
        "Acc-HPO Brier": "{:.4f}",
        "Brier-HPO Brier": "{:.4f}",
    },
)

# %% [markdown]
# `TabICL v2` leads every base model on nested AUC (`0.8798`) and Brier score (`0.1205`) with no tuning, and gets 41.5% of the weight in Caruana GES. The GES blend draws from all five model families and finishes with the best Stage-1 calibration (`0.1211` Brier, `0.8783` AUC).
#
# Across the 6 tunable models, tuning on `neg_brier_score` lowers mean nested Brier (`0.1247` vs. `0.1252`), improving 4 of the 6 models (including `Calibrated SVC` at `-0.0019`, `LightGBM` at `-0.0012`, and `XGBoost` at `+0.23 pp` accuracy / `-0.0006` Brier). Mean accuracy is within ~1 passenger (`0.8296` vs. `0.8308`), and the cleaner probabilities feed directly into GES and Stage 2.
#
# ### 5.4. Grouped feature importance and calibration diagnostics (Stage 1)
# Shuffling `Sex` on its own leaves `Name` (`Mr.`/`Mrs.`/`Miss.`/`Master.`) untouched, creating impossible rows like `Sex=female, Title=Mr` and splitting credit across collinear features (Hooker et al., 2021; Chamma et al., AAAI 2024). Instead, we evaluate five grouped feature blocks:
# 1. **Joint block permutation:** permute all columns in a block together across the 5 outer folds of Repeat 0 and measure the increase in OOF Brier score.
# 2. **Leave-one-block-out (LOCO) refits:** drop each block and refit a fast `LR + XGB + CatBoost` blend across 5-fold CV to measure its unique contribution.

# %%
FEATURE_BLOCKS: list[tuple[str, list[str]]] = [
    ("Sex + Name (Title)", ["Sex", "Name"]),
    ("Class + Fare + Cabin", ["Pclass", "Fare", "Cabin"]),
    ("Family + Ticket Size", ["SibSp", "Parch", "TicketGroupSize"]),
    ("Age (continuous + missing)", ["Age"]),
    ("Port of Embarkation", ["Embarked"]),
]


def _predict_ges(models: list[Pipeline], weights: np.ndarray, X_df: pl.DataFrame) -> np.ndarray:
    probs = np.column_stack([np.asarray(m.predict_proba(X_df))[:, 1] for m in models])
    return probs @ weights


# 1. Joint Block OOF Permutation Importance on Repeat 0 outer folds (GES ensemble)
rng_blk = np.random.default_rng(0)
perm_brier_deltas: dict[str, list[float]] = {name: [] for name, _ in FEATURE_BLOCKS}

for va_idx, fold_models, w_ges in nested_rskf["first_repeat_folds"]:
    X_va = X_raw[va_idx]
    y_va = y_raw[va_idx]
    base_brier = float(brier_score_loss(y_va, _predict_ges(fold_models, w_ges, X_va)))
    for blk_name, cols in FEATURE_BLOCKS:
        drops = []
        for _ in range(10):
            perm_idx = rng_blk.permutation(len(X_va))
            X_perm = X_va.with_columns(
                [
                    pl.Series(c, [X_va[c].to_list()[i] for i in perm_idx], dtype=X_va.schema[c])
                    for c in cols
                ]
            )
            drops.append(
                float(brier_score_loss(y_va, _predict_ges(fold_models, w_ges, X_perm))) - base_brier
            )
        perm_brier_deltas[blk_name].append(float(np.mean(drops)))

# 2. LOCO (Leave-One-Block-Out) Refit Importance (5-fold CV using fast LR + XGB + CatBoost blend)
loco_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
loco_specs = (
    specs_by_name["Logistic Regression"],
    specs_by_name["XGBoost"],
    specs_by_name["CatBoost"],
)


def _neutralize_block(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    exprs = []
    for c in cols:
        if c == "Sex":
            exprs.append(pl.lit("male").alias(c))
        elif c == "Name":
            exprs.append(pl.lit("Neutral, Mr. Passenger").alias(c))
        elif c == "Pclass":
            exprs.append(pl.lit(3).cast(df.schema[c]).alias(c))
        elif c == "Fare":
            exprs.append(pl.lit(14.45).cast(df.schema[c]).alias(c))
        elif c == "Cabin":
            exprs.append(pl.lit(None).cast(df.schema[c]).alias(c))
        elif c in ("SibSp", "Parch"):
            exprs.append(pl.lit(0).cast(df.schema[c]).alias(c))
        elif c == "TicketGroupSize":
            exprs.append(pl.lit(1).cast(df.schema[c]).alias(c))
        elif c == "Age":
            exprs.append(pl.lit(28.0).cast(df.schema[c]).alias(c))
        elif c == "Embarked":
            exprs.append(pl.lit("S").alias(c))
    return df.with_columns(exprs)


def _loco_cv_brier(X_mod: pl.DataFrame) -> float:
    oof = np.zeros(len(y_raw), dtype=float)
    for tr_i, va_i in loco_cv.split(X_mod, y_raw):
        preds = [
            np.asarray(
                build_pipeline(sp_i).fit(X_mod[tr_i], y_raw[tr_i]).predict_proba(X_mod[va_i])
            )[:, 1]
            for sp_i in loco_specs
        ]
        oof[va_i] = np.mean(preds, axis=0)
    return float(brier_score_loss(y_raw, oof))


base_loco_brier = _loco_cv_brier(X_raw)
imp_rows = []
for blk_name, cols in FEATURE_BLOCKS:
    loco_delta = _loco_cv_brier(_neutralize_block(X_raw, cols)) - base_loco_brier
    imp_rows.append(
        {
            "Feature Block": blk_name,
            "Block Perm ΔBrier": round(float(np.mean(perm_brier_deltas[blk_name])), 4),
            "Perm SD": round(float(np.std(perm_brier_deltas[blk_name])), 4),
            "LOCO ΔBrier": round(loco_delta, 4),
        }
    )

block_imp_df = pl.DataFrame(imp_rows).sort("Block Perm ΔBrier", descending=True)
plot_block_importance(block_imp_df)
plt.show()
render_table(
    block_imp_df,
    title="Grouped permutation and LOCO refit importance",
    subtitle="OOF Brier increase when each block is permuted together or dropped and refit",
    key_column="Feature Block",
    highlight_rows=[0],
    formats={
        "Block Perm ΔBrier": "{:+.4f}",
        "Perm SD": "±{:.4f}",
        "LOCO ΔBrier": "{:+.4f}",
    },
)

# %%
ind_ges_prob = nested_rskf["oof_probs"]["GES (Inductive)"]
ind_ges_pred = (ind_ges_prob >= 0.5).astype(int)
plot_oof_diagnostics(
    y_raw,
    ind_ges_prob,
    ind_ges_pred,
    title_subject="Stage-1 GES Ensemble",
)
plt.show()

# %%
# Stage-1 subgroup error breakdown
ind_err_df = train_df.with_columns(
    pl.Series("OOF_Prob", ind_ges_prob),
    pl.Series("OOF_Pred", ind_ges_pred),
    pl.when(pl.col("Age").is_not_null() & (pl.col("Age") <= 12))
    .then(pl.lit("Child (<=12)"))
    .otherwise(pl.lit("Adult / Missing Age"))
    .alias("AgeBucket"),
).with_columns((pl.col("OOF_Pred") != pl.col("Survived")).cast(pl.Int64).alias("IsError"))

subgroup_errors_ind = (
    ind_err_df.group_by("Sex", "Pclass", "AgeBucket")
    .agg(
        pl.len().alias("Count"),
        pl.col("Survived").mean().round(3).alias("True Survival"),
        pl.col("OOF_Prob").mean().round(3).alias("Mean Pred Prob"),
        pl.col("IsError").sum().alias("Errors"),
        (1.0 - pl.col("IsError").mean()).round(3).alias("Accuracy"),
    )
    .sort("Errors", descending=True)
)
render_table(
    subgroup_errors_ind,
    title="Stage-1 GES subgroup error breakdown",
    subtitle="Sorted by error count; over 60% of errors are in 1st-class men and 3rd-class women",
    highlight_rows=[0, 1],
    formats={
        "True Survival": "{:.1%}",
        "Mean Pred Prob": "{:.1%}",
        "Accuracy": "{:.1%}",
    },
)

# %% [markdown]
# Joint permutation and LOCO refits agree on the ranking of the five blocks: `Sex + Name` leads, followed by `Class + Fare + Cabin` and `Family + Ticket Size`, while `Embarked` adds almost nothing once the rest are present.
#
# The CORP reliability diagram shows tight calibration (`MCB` near zero, non-significant Spiegelhalter test). Looking at the error breakdown, over 60% of the remaining mistakes are concentrated in 1st-class adult men and 3rd-class adult women.

# %% [markdown]
# ## Step 6: Group survival modeling, conformal sets, and submission <a id="step6"></a>
#
# ### 6.1. Comparing LOO WCG, GPBoost, and the Stage-2 hierarchical GLMM
# Since 41.9% of `test` shares a `TravelGroupId` with labeled training passengers, family and group outcomes carry useful signal. The catch is that naive target encoding breaks down when a passenger belongs to an unseen group (`SGKF`). Here we compare three approaches:
# 1. **Leave-one-out `WCG_Survival`:** adds the leave-one-out survival rate of women and children in the same ticket/surname group (defaulting to `0.5`) as a tabular feature. Trees split heavily on it, so performance drops when group matches are absent.
# 2. **Mixed-effects boosting (`GPBoost`, Sigrist, JMLR 2022):** fits tree fixed effects $F(x)$ and `TravelGroupId` random intercepts $u_g$ jointly under a Bernoulli-logit likelihood.
# 3. **Stage-2 hierarchical GLMM (`HierarchicalGroupGLMM`):** adds a group random intercept on top of the calibrated Stage-1 GES logits using 31-point Gauss-Hermite quadrature:
#    $$\mathrm{logit}\,P(y_i = 1 \mid x_i, u_{g(i)}) = \mathrm{logit}\,\hat{p}_{\text{GES}}(x_i) + u_{g(i)}, \qquad u_g \sim \mathcal{N}(0, \tau^2)$$
#    with $\hat{\tau}$ fit per fold by minimizing leave-one-out LogLoss on multi-member groups (`|g| >= 2`). Unseen groups get $\hat{u}_g = 0$, so `SGKF` accuracy, AUC, and Brier are identical to Stage 1 by construction, while matched groups use every groupmate's residual $(y_j - \hat{p}_{\text{GES}}(x_j))$.

# %%
# Evaluate Stage-1 GES & Stage-2 Hierarchical GLMM on 5-fold unseen-group Nested SGKF
nested_sgkf = run_repeated_nested_cv(
    X_raw,
    y_raw,
    outer_cv=StratifiedGroupKFold(n_splits=5),
    groups=travel_groups,
    collect_first_repeat_models=False,
)

# Compare against heuristic LOO WCG (XGBoost) and joint mixed-effects GPBoost
cmp_rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=0)
cmp_sgkf = StratifiedGroupKFold(n_splits=5)


def _eval_loo_wcg_xgb(cv_obj: Any, grps: np.ndarray | None = None) -> tuple[float, float, float]:
    accs, aucs, briers = [], [], []
    for tr_i, va_i in cv_obj.split(X_raw, y_raw, grps):
        pipe = build_pipeline(specs_by_name["XGBoost"], feature_set="engineered", use_loo_wcg=True)
        pipe.fit(X_raw[tr_i], y_raw[tr_i])
        p = np.asarray(pipe.predict_proba(X_raw[va_i]))[:, 1]
        accs.append(float(accuracy_score(y_raw[va_i], p >= 0.5)))
        aucs.append(float(roc_auc_score(y_raw[va_i], p)))
        briers.append(float(brier_score_loss(y_raw[va_i], p)))
    return float(np.mean(accs)), float(np.mean(aucs)), float(np.mean(briers))


def _eval_gpboost(cv_obj: Any, grps: np.ndarray | None = None) -> tuple[float, float, float]:
    accs, aucs, briers = [], [], []
    for tr_i, va_i in cv_obj.split(X_raw, y_raw, grps):
        prep = TitanicPreprocessor(feature_set="engineered", impute_age=True).fit(
            X_raw[tr_i], y_raw[tr_i]
        )
        Xtr_np = prep.transform(X_raw[tr_i])
        Xva_np = prep.transform(X_raw[va_i])
        gp_model = gpb.GPModel(
            group_data=X_raw[tr_i]["TravelGroupId"].to_numpy(),
            likelihood="bernoulli_logit",
            num_parallel_threads=2,
        )
        dtrain = gpb.Dataset(Xtr_np, label=y_raw[tr_i])
        bst = gpb.train(
            params={
                "objective": "binary",
                "learning_rate": 0.10,
                "max_depth": 4,
                "num_leaves": 15,
                "min_data_in_leaf": 15,
                "verbose": -1,
            },
            train_set=dtrain,
            gp_model=gp_model,
            num_boost_round=250,
        )
        pred = bst.predict(
            data=Xva_np,
            group_data_pred=X_raw[va_i]["TravelGroupId"].to_numpy(),
            pred_latent=False,
        )
        p = np.asarray(pred["response_mean"], dtype=float)
        accs.append(float(accuracy_score(y_raw[va_i], p >= 0.5)))
        aucs.append(float(roc_auc_score(y_raw[va_i], p)))
        briers.append(float(brier_score_loss(y_raw[va_i], p)))
    return float(np.mean(accs)), float(np.mean(aucs)), float(np.mean(briers))


wcg_r_acc, wcg_r_auc, wcg_r_br = _eval_loo_wcg_xgb(cmp_rskf)
wcg_g_acc, _, wcg_g_br = _eval_loo_wcg_xgb(cmp_sgkf, travel_groups)
gpb_r_acc, gpb_r_auc, gpb_r_br = _eval_gpboost(cmp_rskf)
gpb_g_acc, _, gpb_g_br = _eval_gpboost(cmp_sgkf, travel_groups)

ind_row_r = nested_rskf["summary"].filter(pl.col("Model") == "GES (Inductive)").row(0, named=True)
grp_row_r = (
    nested_rskf["summary"].filter(pl.col("Model") == "Stage-2 Hierarchical GLMM").row(0, named=True)
)
ind_row_g = nested_sgkf["summary"].filter(pl.col("Model") == "GES (Inductive)").row(0, named=True)
grp_row_g = (
    nested_sgkf["summary"].filter(pl.col("Model") == "Stage-2 Hierarchical GLMM").row(0, named=True)
)

group_cmp_df = pl.DataFrame(
    [
        {
            "Strategy": "1. Stage-1 Inductive GES (5 families)",
            "RSKF Acc": ind_row_r["Nested Acc"],
            "RSKF AUC": ind_row_r["Nested AUC"],
            "RSKF Brier": ind_row_r["Nested Brier"],
            "SGKF Acc (0% overlap)": ind_row_g["Nested Acc"],
            "SGKF Brier": ind_row_g["Nested Brier"],
        },
        {
            "Strategy": "2. Heuristic LOO WCG (XGBoost)",
            "RSKF Acc": round(wcg_r_acc, 4),
            "RSKF AUC": round(wcg_r_auc, 4),
            "RSKF Brier": round(wcg_r_br, 4),
            "SGKF Acc (0% overlap)": round(wcg_g_acc, 4),
            "SGKF Brier": round(wcg_g_br, 4),
        },
        {
            "Strategy": "3. Joint Mixed-Effects GPBoost",
            "RSKF Acc": round(gpb_r_acc, 4),
            "RSKF AUC": round(gpb_r_auc, 4),
            "RSKF Brier": round(gpb_r_br, 4),
            "SGKF Acc (0% overlap)": round(gpb_g_acc, 4),
            "SGKF Brier": round(gpb_g_br, 4),
        },
        {
            "Strategy": "4. Stage-2 Hierarchical GLMM (GHQ on GES)",
            "RSKF Acc": grp_row_r["Nested Acc"],
            "RSKF AUC": grp_row_r["Nested AUC"],
            "RSKF Brier": grp_row_r["Nested Brier"],
            "SGKF Acc (0% overlap)": grp_row_g["Nested Acc"],
            "SGKF Brier": grp_row_g["Nested Brier"],
        },
    ]
)

bt_acc = bayesian_correlated_ttest(
    nested_rskf["fold_acc"]["Stage-2 Hierarchical GLMM"],
    nested_rskf["fold_acc"]["GES (Inductive)"],
    n_splits=5,
    rope=0.005,
)
bt_brier = bayesian_correlated_ttest(
    -nested_rskf["fold_brier"]["Stage-2 Hierarchical GLMM"],
    -nested_rskf["fold_brier"]["GES (Inductive)"],
    n_splits=5,
    rope=0.002,
)
print(
    f"Bayesian correlated t-test (Stage-2 GLMM vs. Stage-1 GES on 3x5 RSKF):\n"
    f"  Accuracy (ROPE ±0.5 pp):   Δ = {bt_acc['mean_diff']:+.2%} | "
    f"P(Stage-2 > Stage-1) = {bt_acc['p_a_better']:.1%}, P(ROPE) = {bt_acc['p_rope']:.1%}\n"
    f"  Brier    (ROPE ±0.002):    Δ = {-bt_brier['mean_diff']:+.4f} | "
    f"P(Stage-2 better)    = {bt_brier['p_a_better']:.1%}, P(ROPE) = {bt_brier['p_rope']:.1%}"
)
render_table(
    group_cmp_df,
    title="Group-aware modeling comparison (RSKF vs. unseen-group SGKF)",
    subtitle="Stage-2 GLMM improves shared-group RSKF without hurting unseen-group SGKF",
    key_column="Strategy",
    highlight_rows=[3],
    formats={
        "RSKF Acc": "{:.1%}",
        "RSKF AUC": "{:.4f}",
        "RSKF Brier": "{:.4f}",
        "SGKF Acc (0% overlap)": "{:.1%}",
        "SGKF Brier": "{:.4f}",
    },
)

# %% [markdown]
# LOO `WCG_Survival` reaches `84.6%` on `RSKF` (`0.1137` Brier), but drops 2.8 pp on unseen groups (`SGKF = 80.6%`, `Brier = 0.1373`). `GPBoost` holds `SGKF` at `83.4%` with its random intercepts.
#
# The Stage-2 hierarchical GLMM gets the best of both: `84.6%` `RSKF` accuracy (`+1.65 pp` over Stage-1 GES), the lowest `RSKF` Brier score (`0.1129`, 94.7% posterior probability of lower Brier in the Bayesian correlated $t$-test), and unchanged `83.4%` `SGKF` accuracy (`0.1252` Brier).
#
# ### 6.2. Stage-2 diagnostics, subgroup errors, and conformal prediction
# We run the same diagnostics on the selected Stage-2 model:
# 1. CORP reliability diagram and Brier decomposition (`UNC - DSC + MCB`) comparing Stage 1 and Stage 2.
# 2. Subgroup error counts before and after adding group random intercepts across `Sex x Pclass x AgeBucket`.
# 3. Mondrian conformal prediction (`alpha = 0.10`, stratified by `Sex x Pclass`) to get 90% finite-sample coverage per group and separate confident singletons (`{0}` or `{1}`) from uncertain cases (`{0, 1}`).

# %%
grp_glmm_prob = nested_rskf["oof_probs"]["Stage-2 Hierarchical GLMM"]
grp_glmm_pred = (grp_glmm_prob >= 0.5).astype(int)

plot_oof_diagnostics(
    y_raw,
    grp_glmm_prob,
    grp_glmm_pred,
    title_subject="Stage-2 Hierarchical GLMM",
    baseline_oof_prob=ind_ges_prob,
    baseline_label="Stage-1 GES",
)
plt.show()

corp_ind = corp_brier_decomposition(y_raw, ind_ges_prob)
corp_grp = corp_brier_decomposition(y_raw, grp_glmm_prob)
corp_cmp_df = pl.DataFrame(
    [
        {
            "Stage": "Stage-1 Inductive GES",
            "OOF Acc": round(float(accuracy_score(y_raw, ind_ges_pred)), 4),
            "OOF AUC": round(float(roc_auc_score(y_raw, ind_ges_prob)), 4),
            "Brier": round(corp_ind.brier, 4),
            "UNC": round(corp_ind.unc, 4),
            "DSC (↑)": round(corp_ind.dsc, 4),
            "MCB (↓)": round(corp_ind.mcb, 4),
            "Spiegelhalter p": round(corp_ind.spiegelhalter_p, 3),
        },
        {
            "Stage": "Stage-2 Hierarchical GLMM",
            "OOF Acc": round(float(accuracy_score(y_raw, grp_glmm_pred)), 4),
            "OOF AUC": round(float(roc_auc_score(y_raw, grp_glmm_prob)), 4),
            "Brier": round(corp_grp.brier, 4),
            "UNC": round(corp_grp.unc, 4),
            "DSC (↑)": round(corp_grp.dsc, 4),
            "MCB (↓)": round(corp_grp.mcb, 4),
            "Spiegelhalter p": round(corp_grp.spiegelhalter_p, 3),
        },
    ]
)
render_table(
    corp_cmp_df,
    title="Stage-1 vs. Stage-2 OOF calibration (CORP decomposition)",
    subtitle=(
        "Random intercepts lift discrimination (DSC ↑) while keeping miscalibration (MCB) small"
    ),
    key_column="Stage",
    highlight_rows=[1],
    formats={
        "OOF Acc": "{:.1%}",
        "OOF AUC": "{:.4f}",
        "Brier": "{:.4f}",
        "UNC": "{:.4f}",
        "DSC (↑)": "{:.4f}",
        "MCB (↓)": "{:.4f}",
        "Spiegelhalter p": "{:.3f}",
    },
)

# %%
# Before/after subgroup error reduction + Mondrian Conformal Prediction (alpha = 0.10, Sex x Pclass)
delta_err_df = (
    train_df.with_columns(
        pl.when(pl.col("Age").is_not_null() & (pl.col("Age") <= 12))
        .then(pl.lit("Child (<=12)"))
        .otherwise(pl.lit("Adult / Missing"))
        .alias("AgeBucket"),
        pl.Series("IndErr", (ind_ges_pred != y_raw).astype(int)),
        pl.Series("GrpErr", (grp_glmm_pred != y_raw).astype(int)),
    )
    .group_by("Sex", "Pclass", "AgeBucket")
    .agg(
        pl.len().alias("Count"),
        pl.col("IndErr").sum().alias("Inductive Errors"),
        pl.col("GrpErr").sum().alias("Group-Aware Errors"),
    )
    .with_columns((pl.col("Group-Aware Errors") - pl.col("Inductive Errors")).alias("Delta"))
    .sort("Inductive Errors", descending=True)
)

strata_train = np.array(
    [
        f"{s}_P{c}"
        for s, c in zip(train_df["Sex"].to_list(), train_df["Pclass"].to_list(), strict=True)
    ]
)
conformal_df, oof_set_sizes, oof_covered, mondrian_q_map = mondrian_conformal_oof(
    y_raw, grp_glmm_prob, strata_train, alpha=0.10, n_splits=5, random_state=0
)

print(
    f"Mondrian Conformal Summary (target >= 90% per Sex x Pclass): "
    f"Overall coverage = {oof_covered.mean():.1%} | "
    f"Confident singletons = {(oof_set_sizes == 1).mean():.1%} | "
    f"Uncertain {{0, 1}} = {(oof_set_sizes == 2).mean():.1%}"
)
plot_subgroup_uncertainty_and_gains(delta_err_df, conformal_df, alpha=0.10)
plt.show()
render_table(
    conformal_df,
    title="Mondrian conformal summary (90% target coverage)",
    subtitle="5-fold OOF coverage and uncertain-set rates by Sex \u00d7 Pclass",
    key_column="Stratum",
    formats={
        "Coverage": "{:.1%}",
        "Singleton Rate": "{:.1%}",
        "Uncertain {0,1}": "{:.1%}",
        "Quantile q": "{:.3f}",
    },
)

# %% [markdown]
# Adding Stage-2 random intercepts lifts discrimination (`CORP DSC` `0.1213 -> 0.1306`) while keeping miscalibration low (`MCB = 0.0051`, Spiegelhalter $p = 0.57$), lowering pooled OOF Brier from `0.1202` to `0.1111` and raising OOF AUC from `0.8736` to `0.8942`.
#
# Because the GLMM pools residuals across all members of a travel group (including men), the biggest error drop is in 1st-class adult men (`50 -> 41`, `-9` errors), followed by 3rd-class adult women (`47 -> 42`, `-5`) and 3rd-class adult men (`37 -> 33`, `-4`).
#
# Mondrian conformal prediction achieves `91.8%` overall OOF coverage, giving singleton sets for `80.2%` of passengers and flagging `19.8%` as uncertain `{0, 1}`, mostly in `male_P1` (`54.9%` uncertain) and `female_P3` (`36.1%`).
#
# ### 6.3. Full-data refit and submission
# We refit all 8 Stage-1 models on all 891 training rows (tuning the 6 classical models on `neg_brier_score`), fit GES weights on 5-fold inner OOF predictions, fit the final `HierarchicalGroupGLMM`, and write `test` predictions to `../output/submission.csv`.

# %%
final_inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
final_inner_oofs: list[np.ndarray] = []
final_test_probs_list: list[np.ndarray] = []
tuned_rows: list[dict[str, Any]] = []

for spec in MODEL_SPECS:
    pipe = build_pipeline(spec, feature_set="engineered")
    if spec.param_grid is not None:
        gs = GridSearchCV(
            pipe, spec.param_grid, cv=final_inner_cv, scoring="neg_brier_score", n_jobs=-1
        )
        gs.fit(X_raw, y_raw)
        best_est = gs.best_estimator_
        clean_params = ", ".join(
            f"{k.split('__')[-1]}={v}" for k, v in sorted(gs.best_params_.items())
        )
    else:
        best_est = pipe.fit(X_raw, y_raw)
        clean_params = "default (no tuning)"

    oof_m = _fit_inner_oof(spec, best_est, X_raw, y_raw, final_inner_cv)
    final_inner_oofs.append(oof_m)
    final_test_probs_list.append(np.asarray(best_est.predict_proba(X_test_raw))[:, 1])
    tuned_rows.append(
        {
            "Model": spec.name,
            "Family": spec.family,
            "5-Fold OOF Acc": round(float(accuracy_score(y_raw, oof_m >= 0.5)), 4),
            "5-Fold OOF Brier": round(float(brier_score_loss(y_raw, oof_m)), 4),
            "Selected Hyperparameters": clean_params,
        }
    )

P_final_in = np.column_stack(final_inner_oofs)
P_final_test = np.column_stack(final_test_probs_list)
final_ges_w = greedy_ensemble_weights(P_final_in, y_raw, n_iters=50)

p_ges_train_oof = P_final_in @ final_ges_w
p_ges_test = P_final_test @ final_ges_w

final_glmm = HierarchicalGroupGLMM().fit(p_ges_train_oof, y_raw, X_raw["TravelGroupId"].to_numpy())
test_probs = final_glmm.predict_proba(p_ges_test, X_test_raw["TravelGroupId"].to_numpy())
test_pred_arr = (test_probs >= 0.5).astype(int)

# Score test passengers with our 90% Mondrian conformal quantiles
strata_test = np.array(
    [
        f"{s}_P{c}"
        for s, c in zip(X_test_raw["Sex"].to_list(), X_test_raw["Pclass"].to_list(), strict=True)
    ]
)
test_uncertain = np.array(
    [
        (test_probs[i] <= mondrian_q_map[strata_test[i]])
        and ((1.0 - test_probs[i]) <= mondrian_q_map[strata_test[i]])
        for i in range(len(test_probs))
    ]
)

output_dir = Path("../output")
output_dir.mkdir(parents=True, exist_ok=True)
submission_path = output_dir / "submission.csv"
submit = pl.DataFrame({"PassengerId": X_test_raw["PassengerId"], "Survived": test_pred_arr})
submit.write_csv(submission_path)

matched_test = sum(str(g) in final_glmm.post_u_ for g in X_test_raw["TravelGroupId"].to_list())
tau2_final = final_glmm.tau_**2
print(
    f"Saved {len(submit)} predictions to {submission_path}\n"
    f"  Train survival: {float(y_raw.mean()):.1%} vs. Predicted test survival: "
    f"{float(test_pred_arr.mean()):.1%} ({int(test_pred_arr.sum())} survived, "
    f"{int((test_pred_arr == 0).sum())} perished)\n"
    f"  Final Stage-2 GLMM tau = {final_glmm.tau_:.2f} (tau^2 = {tau2_final:.2f}) | "
    f"Test rows with posterior group shift: {matched_test}/{len(submit)} "
    f"({matched_test / len(submit):.1%})\n"
    f"  Test Mondrian conformal (90% target): {(~test_uncertain).mean():.1%} singletons, "
    f"{test_uncertain.mean():.1%} uncertain {{0, 1}}"
)

final_refit_df = (
    pl.DataFrame(tuned_rows)
    .with_columns(pl.Series("GES Weight", [round(float(w), 3) for w in final_ges_w]))
    .sort("GES Weight", descending=True)
)
render_table(
    final_refit_df,
    title="Final refit and GES weights",
    subtitle="Refit on all 891 training rows; GES weights fit on 5-fold OOF Brier",
    key_column="Model",
    highlight_rows=[0],
    badge_columns={"Family": family_badge_styles()},
    wrap_columns={"Selected Hyperparameters"},
    formats={
        "5-Fold OOF Acc": "{:.1%}",
        "5-Fold OOF Brier": "{:.4f}",
        "GES Weight": "{:.1%}",
    },
)

# %% [markdown]
# ## Conclusions <a id="conclusions"></a>
#
# 1. `TabICL v2` works well out of the box on small tabular datasets: without tuning, it matches or beats tuned GBDTs on `RSKF`, leads on unseen-group `SGKF`, and gets the largest weight in the Caruana GES ensemble.
# 2. On fewer than 900 rows, tuning hyperparameters and ensemble weights on Brier score (`neg_brier_score`) instead of 0-1 accuracy gives better probability calibration without hurting accuracy, and CORP decomposition plus Bayesian correlated $t$-tests keep small fold differences in perspective.
# 3. Fitting a random-intercept GLMM over `TravelGroupId` on top of the Stage-1 logits captures shared family outcomes (improving accuracy, AUC, Brier, and LogLoss) while leaving unseen-group (`SGKF`) performance untouched, unlike leave-one-out `WCG_Survival` target encoding.
# 4. Mondrian conformal prediction puts numbers on the remaining uncertainty: roughly 80% of passengers get confident singleton predictions, while the other ~20% (mainly 1st-class men and 3rd-class women) sit in hard-to-separate strata.
#
# *Comments and critical feedback are always welcome.*
