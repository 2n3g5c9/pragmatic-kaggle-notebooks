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
# This notebook has been heavily influenced by those *great* contributions:
# * [A Data Science Framework: To Achieve 99% Accuracy](https://www.kaggle.com/code/ldfreeman3/a-data-science-framework-to-achieve-99-accuracy) by LD Freeman
# * [Titanic Top 4% with ensemble modeling](https://www.kaggle.com/code/yassineghouzam/titanic-top-4-with-ensemble-modeling) by Yassine Ghouzam
# * [Titanic: 2nd degree families and majority voting](https://www.kaggle.com/code/erikbruin/titanic-2nd-degree-families-and-majority-voting) by Erik Bruin
# * [Pytanic](https://www.kaggle.com/code/headsortails/pytanic) by Heads or Tails
# * [Divide and Conquer [0.82296]](https://www.kaggle.com/code/pliptor/divide-and-conquer-0-82296) by Oscar Takeshita
# * [Titanic [0.82] - [0.83]](https://www.kaggle.com/code/konstantinmasich/titanic-0-82-0-83) by Konstantin

# %% [markdown]
# ## Our data science workflow
# * [**Step 1:** Defining the problem (description and objective)](#step1)
# * [**Step 2:** Gathering the data (automatic downloading)](#step2)
# * [**Step 3:** Performing exploratory data analysis (covariate shift, domain structure)](#step3)
# * [**Step 4:** Building a leakage-free preprocessing & feature pipeline](#step4)
# * [**Step 5:** Modeling, ablation, nested CV, ensembling & error analysis](#step5)
# * [**Step 6:** Group-level domain signal, final verification & submission](#step6)
# * [**Conclusions & Changelog**](#conclusions)
#
# > **Results at a Glance**
# > * **Data & split overlap:** `891` labeled training passengers and `418` test passengers (`36.4%` of test rows share a `Ticket` with at least one training passenger).
# > * **Strictly inductive nested 5x5 CV (27 engineered features, 7 models across 4 families):** `82.7%` Soft Voting accuracy (`0.867` AUC, `0.124` Brier), with compact domain features outperforming sparse `Deck`/`TicketPrefix` expansions across every model family.
# > * **Group-aware nested 5x5 CV (+ fold-isolated Woman-Child-Group survival):** `84.9%` Soft Voting accuracy (`0.883` AUC, `0.114` Brier — tied for lowest Brier overall and highest AUC among ensembles), selected for final submission (`36.8%` predicted test survival vs. `38.4%` training survival).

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
# ### Objective
# Predict who survived and who did not during the Titanic disaster based on passenger records: **BINARY CLASSIFICATION PROBLEM** evaluated on **accuracy**.
#
# #### Dataset & Goal
# We denote our training dataset by $(X, Y) \in \chi^m \times \{0, 1\}^m$ with $m = 891$ labeled passengers, where $y \mid x \sim \mathrm{Bernoulli}(\eta(x))$ and $\eta(x) = \mathrm{P}(y = 1 \mid x)$. We seek a classifier $h \colon \chi \to \{0, 1\}$ with low generalization risk $\mathcal{R}(h) = \mathrm{P}(h(x) \neq y)$.
#
# Because $m = 891$ is small, the pragmatic discipline here is threefold:
# 1. **Zero validation leakage:** every learned statistic—imputation medians/modes, MICE age regression, category vocabularies, optional numeric scaling, and group survival statistics—is fitted strictly inside each cross-validation training fold via a scikit-learn `Pipeline`.
# 2. **Unbiased model selection:** feature changes are tested by systematic ablation on repeated CV, and hyperparameter-tuned ensembles are evaluated with **nested cross-validation** rather than reusing the tuning split.
# 3. **Evidence over intuition:** decisions are guided by effect sizes, out-of-fold (OOF) permutation importance, calibration/threshold diagnostics, and subgroup error analysis.
#
# For theoretical background on binary classification, see [MIT 18.657: Mathematics of Machine Learning](https://ocw.mit.edu/courses/18-657-mathematics-of-machine-learning-fall-2015/pages/lecture-notes/).

# %% [markdown]
# ## Step 2: Gathering the data <a id="step2"></a>
# The data is available online as 3 CSV files at [https://www.kaggle.com/competitions/titanic/data](https://www.kaggle.com/competitions/titanic/data).
#
# Let's download them automatically if they are not already on disk.

# %%
import subprocess
import zipfile
from pathlib import Path

input_dir = Path("../input")
input_dir.mkdir(parents=True, exist_ok=True)

required_files = ("train.csv", "test.csv")
files_on_disk = all((input_dir / filename).is_file() for filename in required_files)

if not files_on_disk:
    # Download the files using Kaggle credentials (~/.kaggle/kaggle.json or KAGGLE_API_TOKEN)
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
else:
    print("Files are already on disk.")

# %% [markdown]
# ## Step 3: Performing exploratory data analysis <a id="step3"></a>
#
# ### 3.1. Import libraries, display settings & visualization theme
# **Data manipulation** is `polars`-based, **visualization** is `matplotlib`/`seaborn`-based, and **modeling** combines `scikit-learn` with `xgboost`, `lightgbm`, and `catboost`. Reusable editorial chart builders and statistical utilities live in [`titanic_helpers/`](./titanic_helpers/) so the notebook stays focused on analysis and modeling. Warnings remain enabled (no global suppression) so convergence or API issues surface immediately.

# %%
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import catboost
import IPython
import lightgbm as lgb
import matplotlib
import numpy as np
import polars as pl
import scipy as sp
import sklearn
import xgboost
from catboost import CatBoostClassifier
from scipy.stats import ks_2samp
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_score,
    cross_validate,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from titanic_helpers import (
    apply_editorial_theme,
    cramers_v,
    eta_squared,
    plot_ablation_progression,
    plot_baseline_cv_comparison,
    plot_effect_size_comparison,
    plot_fare_transformation,
    plot_missingness_comparison,
    plot_numerical_correlations,
    plot_oof_diagnostics,
    plot_permutation_importance,
    plot_sex_pclass_age_interaction,
    plot_survival_distributions,
    plot_survival_overview_grid,
    summarize_dataset_schema,
)
from xgboost import XGBClassifier

# Render Polars tables cleanly without clipping columns or cluttering headers
pl.Config.set_tbl_cols(20)
pl.Config.set_tbl_rows(20)
pl.Config.set_fmt_str_lengths(80)
pl.Config.set_tbl_width_chars(140)
pl.Config.set_tbl_hide_dataframe_shape(True)
pl.Config.set_tbl_hide_column_data_types(True)
apply_editorial_theme()

print("Runtime & library versions:")
print("-" * 28)
print(f"Python:       {sys.version.split()[0]}")
print(f"Polars:       {pl.__version__}")
print(f"NumPy:        {np.__version__}")
print(f"SciPy:        {sp.__version__}")
print(f"scikit-learn: {sklearn.__version__}")
print(f"XGBoost:      {xgboost.__version__}")
print(f"LightGBM:     {lgb.__version__}")
print(f"CatBoost:     {catboost.__version__}")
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
# | **Fare** | **Total group ticket fare** (shared by ticket-mates) | N/A | Continuous |
# | **Cabin** | Cabin code (~77% missing; leading letter = deck) | N/A | Mixed |
# | **Embarked** | Port of embarkation | C = Cherbourg, Q = Queenstown, S = Southampton | Categorical |

# %%
train_df = pl.read_csv(input_dir / "train.csv")
test_df = pl.read_csv(input_dir / "test.csv")

train_surv_rate = float(train_df.select(pl.col("Survived").mean()).item())
print(
    f"Train shape: {train_df.shape} | Test shape: {test_df.shape} | "
    f"Train survival rate: {train_surv_rate:.1%}"
)
train_df.sample(10, seed=0)

# %%
# Compact side-by-side schema, missingness, cardinality & distribution summary
summarize_dataset_schema(train_df, test_df)

# %%
plot_missingness_comparison(train_df, test_df)

# %% [markdown]
# Missingness profiles match closely across splits: `Cabin` is missing for ~77-78% of passengers, `Age` for ~20%, `Embarked` for 2 training rows, and `Fare` for 1 test row (`PassengerId = 1044`, a 3rd-class solo passenger from Southampton).

# %% [markdown]
# ### 3.3. Train vs. Test covariate shift: adversarial validation & effect sizes
# On a small dataset ($N_{\text{train}} = 891$, $N_{\text{test}} = 418$), comparing splits with plug-in binned Jensen-Shannon divergence conflates bin count with shift (finite-sample JSD scales with $K / N$), and running 15+ separate $\chi^2$ $p$-value tests loses power on the smaller test split.
#
# Instead, we test covariate shift with two scale-invariant checks:
# * **Adversarial validation:** train a cross-validated classifier to distinguish `train` from `test` rows (excluding `PassengerId`). ROC-AUC near `0.50` confirms the splits follow essentially the same feature distribution.
# * **Marginal & association checks:** two-sample Kolmogorov-Smirnov (KS) tests for numerical features, plus side-by-side **effect sizes** (ANOVA $\eta^2$ for categorical-vs-continuous pairs, Cramér's $V$ for categorical pairs), which do not shrink mechanically with $N$.

# %%
# 1. Adversarial validation: can a model tell Train from Test?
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
adv_rf = RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_leaf=5, random_state=0)
adv_scores = cross_val_score(adv_rf, X_adv, y_adv, cv=adv_cv, scoring="roc_auc")
print(
    f"Adversarial Validation ROC-AUC (5-fold CV): "
    f"{adv_scores.mean():.3f} ± {adv_scores.std():.3f}  (0.50 = indistinguishable splits)"
)

# 2. Marginal two-sample KS tests for numerical features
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
pl.DataFrame(ks_rows)

# %%
# 3. Effect-size comparison (Train vs. Test): ANOVA eta^2 and Cramer's V
assoc_rows = []
for cat_col in ["Pclass", "Sex", "Embarked"]:
    for num_col in ["Age", "Fare"]:
        tr_e = eta_squared(train_df, cat_col, num_col)
        te_e = eta_squared(test_df, cat_col, num_col)
        assoc_rows.append(
            {
                "Pair": f"{cat_col} -> {num_col}",
                "Metric": "ANOVA eta^2",
                "Train": round(tr_e, 3),
                "Test": round(te_e, 3),
                "Abs Diff": round(abs(tr_e - te_e), 3),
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
            "Metric": "Cramer's V",
            "Train": round(tr_v, 3),
            "Test": round(te_v, 3),
            "Abs Diff": round(abs(tr_v - te_v), 3),
        }
    )

assoc_df = pl.DataFrame(assoc_rows)
plot_effect_size_comparison(assoc_df, len(train_df), len(test_df))

# %% [markdown]
# **Takeaway:** Adversarial validation ROC-AUC is `~0.54`, all marginal KS tests are non-significant ($p > 0.10$), and feature-feature effect sizes track closely across train and test (with `Pclass -> Fare` at $\eta^2 \approx 0.35\text{-}0.39$, which directly supports conditioning `Fare` imputation on `Pclass` rather than using the global median).

# %% [markdown]
# ### 3.4. Domain structure & key survival patterns
# Let's inspect numerical correlations and the specific domain structures that drive feature engineering:
# 1. **Age:** non-monotonic child survival spike (`Age <= 12`, especially among boys) vs. young adults (`19-26`).
# 2. **Fare & Tickets:** `Fare` is the **total group ticket price** shared across everyone on the same `Ticket`.
# 3. **Family size:** inverted-U survival curve (solo vs. small families of 2-4 vs. large families of 5+).
# 4. **Categorical & missingness signals:** `Sex`, `Pclass`, `Embarked`, `HasCabin`, and honorific `Title`.

# %%
plot_numerical_correlations(train_df, test_df)

# %%
# Age density by survival + clean age-band survival breakdown
plot_survival_distributions(train_df, "Age")

age_bands = (
    train_df.filter(pl.col("Age").is_not_null())
    .with_columns(
        pl.when(pl.col("Age") <= 12)
        .then(pl.lit(1))
        .when(pl.col("Age") <= 18)
        .then(pl.lit(2))
        .when(pl.col("Age") <= 26)
        .then(pl.lit(3))
        .when(pl.col("Age") <= 40)
        .then(pl.lit(4))
        .otherwise(pl.lit(5))
        .alias("_order"),
        pl.when(pl.col("Age") <= 12)
        .then(pl.lit("Child (<=12)"))
        .when(pl.col("Age") <= 18)
        .then(pl.lit("Teen (13-18)"))
        .when(pl.col("Age") <= 26)
        .then(pl.lit("Young adult (19-26)"))
        .when(pl.col("Age") <= 40)
        .then(pl.lit("Adult (27-40)"))
        .otherwise(pl.lit("Older (41+)"))
        .alias("AgeBand"),
    )
    .group_by("_order", "AgeBand")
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
    .sort("_order")
    .drop("_order")
)
age_bands

# %% [markdown]
# Notice how critical the age cutpoint is:
# * **Children (`Age <= 12`)** survived at **58.0%** overall—and **boys (`<= 12`) survived at 56.8% vs. 17.3% for adult males** (more than 3x higher).
# * **Young adults (`19-26`)** had the **lowest survival band (33.3%)**. Coarse quantile binning (`Age <= 26`) blends high-survival children with low-survival young adults and washes out the signal (`40.8%` for `<= 26` vs. `40.5%` for `> 26`). We therefore engineer an explicit `IsChild (Age <= 12)` indicator while retaining continuous imputed `Age` and an `AgeMissing` flag.

# %%
# Reusable deterministic row-level extractors shared between EDA and TitanicPreprocessor
def add_manifest_ticket_size(
    train: pl.DataFrame,
    test: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Attach unsupervised full-manifest TicketGroupSize to train and test."""
    ticket_counts = (
        pl.concat([train.select("Ticket"), test.select("Ticket")])
        .group_by("Ticket")
        .len()
        .rename({"len": "TicketGroupSize"})
    )
    return (
        train.join(ticket_counts, on="Ticket", how="left"),
        test.join(ticket_counts, on="Ticket", how="left"),
    )


def extract_passenger_attributes(df: pl.DataFrame) -> pl.DataFrame:
    """Derive deterministic row-level attributes using zero cross-row statistics."""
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


train_full, test_full = add_manifest_ticket_size(train_df, test_df)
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

# Shared tickets show that Fare records the TOTAL group booking price across Train + Test
pl.concat(
    [
        train_df.select(
            "PassengerId", "Pclass", "Name", "Ticket", "Fare", "SibSp", "Parch"
        ).with_columns(pl.lit("train").alias("Split")),
        test_df.select(
            "PassengerId", "Pclass", "Name", "Ticket", "Fare", "SibSp", "Parch"
        ).with_columns(pl.lit("test").alias("Split")),
    ]
).filter(pl.col("Ticket").is_in(["PC 17755", "19950"])).sort("Ticket", "PassengerId")

# %%
plot_fare_transformation(train_eda)

# %%
plot_survival_overview_grid(train_eda)

# %% [markdown]
# Every panel points directly to a concrete feature choice:
# * **`Sex` x `Pclass`** is the primary axis of separation.
# * **`HasCabin`** captures a massive survival split (**66.7%** vs. **30.0%**) in a single binary bit, without needing 8 sparse `Deck_*` indicators.
# * **`Title`** isolates boys (`Master`: **57.5%** vs. `Mr`: **15.7%**) and married vs. unmarried women even when `Age` is missing.
# * **`FamilyGroup`** captures the non-monotonic inverted-U: small families (2-4) survived at **57.9%**, whereas solo travelers (**30.4%**) and large families of 5+ (**16.1%**) fared much worse.

# %%
plot_sex_pclass_age_interaction(train_df)

# %% [markdown]
# **3-way interaction takeaway:** Pooling `13-18` and `19-26` into `13-26` keeps per-panel headcounts legible and exposes the exact decision boundary:
# * **Near-deterministic regimes:** 1st- and 2nd-class women survived at **85-100%** across adult and missing-age bands (96.8% and 92.1% overall; the sole 1st-class girl <=12 is `n=1`), and 1st/2nd-class boys (`<=12`) survived at **100%**, whereas 2nd- and 3rd-class adult men with known ages survived at **<=17%**.
# * **High-uncertainty regimes:** **3rd-class women** (~50% survival) and **1st-class adult men** (~35% survival) account for most irreducible ambiguity—directly motivating the explicit `Pclass_Sex` interaction feature in Step 4 and the group-level survival deep-dive in Step 6.

# %% [markdown]
# ## Step 4: Building a leakage-free preprocessing & feature pipeline <a id="step4"></a>
#
# ### 4.1. Why we keep all 891 passengers (no outlier pruning)
# Pruning top-1% numerical outliers with `IsolationForest` on raw `Age`, `Fare`, `Parch`, and `SibSp` before CV is counterproductive on Titanic. Inspecting those extreme rows explains why:
# * Three are the `Fare = 512.33` 1st-class survivors on ticket `PC 17755` (Cardeza/Ward/Lesurer); Mrs. Cardeza (`PassengerId = 1235`) is in `test.csv` on the **exact same ticket**.
# * Four are the Fortune family on ticket `19950` (`Fare = 263.0`); two more Fortune relatives (`945`, `961`) are in `test.csv` on `19950`.
# * The remaining passenger belongs to a large 3rd-class family (`Goodwin`), mirroring the `Sage` family in `test.csv`.
#
# Dropping valid tail passengers removes test-like regimes from training and artificially inflates CV scores by removing hard/extreme rows from validation folds. Using `FarePerPerson = Fare / TicketGroupSize` resolves the group-fare distortion naturally while keeping all 891 training passengers.
#
# ### 4.2. Unsupervised passenger-manifest context (`TicketGroupSize`)
# Like `SibSp` and `Parch` (which already count relatives who happen to fall in `test.csv`), `TicketGroupSize` counts how many passengers on the ship manifest share a `Ticket` string. This uses **zero survival labels**, though we note explicitly that counting tickets across `train + test` is a transductive manifest attribute (available because the full passenger manifest is known prior to departure).

# %%
shared_tickets = set(train_df["Ticket"].to_list()) & set(test_df["Ticket"].to_list())
test_shared_rows = int(test_df["Ticket"].is_in(list(shared_tickets)).sum())
print(
    f"Shared tickets between train and test: {len(shared_tickets)} "
    f"({test_shared_rows}/{len(test_df)} = {test_shared_rows / len(test_df):.1%} of test rows)"
)

# %% [markdown]
# ### 4.3. Encapsulating all learned transforms in `TitanicPreprocessor`
# Every learned parameter is fitted strictly inside `fit()` on each CV training fold:
# 1. **Conditional `Fare` imputation:** `(Pclass, Embarked)` training median (falling back to `Pclass` median, then global median), so `PassengerId = 1044` (solo 3rd-class from `S`) receives `8.05` instead of the global `14.45`.
# 2. **Per-person log fare:** `LogFarePerPerson = log1p(Fare / TicketGroupSize)` retained continuously (no redundant log-then-quantile-binning).
# 3. **Readable `Title` categories:** rare titles (`count < 10` in the training fold) map to `"Rare"`; `OneHotEncoder(handle_unknown="ignore")` preserves readable column names (`Title_Master`, `Title_Miss`, ...) and avoids any train/test `drop_first` mismatch while maintaining symmetric L2 regularization across categories.
# 4. **Fold-local MICE `Age` imputation + `AgeMissing` + `IsChild (Age <= 12)`:** `IterativeImputer` fits inside each fold on `Age`, `Pclass`, `Sex`, `LogFarePerPerson`, `Family_Size`, and `Title`, clipped to `[0.42, 80.0]`.
# 5. **Targeted numeric scaling:** `scale_numeric=True` standardizes **only continuous/ordinal columns** for linear, SVM, and KNN pipelines—preventing rare one-hot indicators from exploding Euclidean distances in KNN—while tree models run unscaled (`scale_numeric=False`).
# 6. **Optional fold-isolated Woman-Child-Group survival (`use_oof_group_survival`):** disabled throughout Step 5 (strictly inductive) and evaluated explicitly in Step 6 with leave-one-out calculation on training rows and fold-train-only lookup on validation/test rows.

# %%
# Declarative feature-set definitions used across Step 5 ablation and final modeling:
# name -> (numeric_cols, binary_cols, categorical_cols)
FEATURE_SETS: dict[str, tuple[list[str], list[str], list[str]]] = {
    "raw_clean": (
        ["Pclass", "Age_imp", "LogFare", "SibSp", "Parch"],
        ["Sex_num"],
        ["Embarked_clean"],
    ),
    "plus_title_family": (
        ["Pclass", "Age_imp", "LogFare", "Family_Size"],
        ["Sex_num", "IsAlone"],
        ["Embarked_clean", "Title", "FamilyGroup"],
    ),
    "plus_fare_ticket": (
        ["Pclass", "Age_imp", "LogFarePerPerson", "Family_Size", "TicketGroupSize"],
        ["Sex_num", "IsAlone"],
        ["Embarked_clean", "Title", "FamilyGroup"],
    ),
    "engineered": (
        ["Pclass", "Age_imp", "LogFarePerPerson", "Family_Size", "TicketGroupSize"],
        ["Sex_num", "HasCabin", "AgeMissing", "IsChild", "IsAlone"],
        ["Embarked_clean", "Title", "FamilyGroup", "Pclass_Sex"],
    ),
    "high_card_sparse": (
        ["Pclass", "Age_imp", "LogFarePerPerson", "Family_Size", "TicketGroupSize"],
        ["Sex_num", "HasCabin", "AgeMissing", "IsChild", "IsAlone"],
        ["Embarked_clean", "Title", "FamilyGroup", "Deck", "TicketPrefix"],
    ),
}


class TitanicPreprocessor(BaseEstimator, TransformerMixin):
    """Leakage-free Polars -> NumPy feature transformer fitted strictly per CV fold."""

    def __init__(
        self,
        *,
        feature_set: str = "engineered",
        scale_numeric: bool = False,
        child_age_threshold: float = 12.0,
        min_title_count: int = 10,
        use_oof_group_survival: bool = False,
    ) -> None:
        self.feature_set = feature_set
        self.scale_numeric = scale_numeric
        self.child_age_threshold = child_age_threshold
        self.min_title_count = min_title_count
        self.use_oof_group_survival = use_oof_group_survival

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

    def _compute_wcg_survival(self, df: pl.DataFrame) -> np.ndarray:
        """Compute leave-one-out WCG survival on train rows and fold-train lookup on unseen rows."""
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
            if pid in self.train_ids_:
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

        df = df.with_columns(
            pl.col("Fare_clean").clip(lower_bound=0.0).log1p().alias("LogFare"),
            pl.col("FarePerPerson").clip(lower_bound=0.0).log1p().alias("LogFarePerPerson"),
            (pl.col("Age_imp") <= self.child_age_threshold).cast(pl.Int64).alias("IsChild"),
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
        if self.use_oof_group_survival:
            df = df.with_columns(pl.Series("WCG_Survival", self._compute_wcg_survival(df)))

        num_cols, bin_cols, cat_cols = FEATURE_SETS[self.feature_set]
        if self.use_oof_group_survival:
            num_cols = [*num_cols, "WCG_Survival"]

        return df.select(num_cols), df.select(bin_cols), df.select(cat_cols)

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

        df = self._impute_fare_and_embarked(df)
        df = df.with_columns(
            (pl.col("Fare_clean") / pl.col("TicketGroupSize")).alias("FarePerPerson")
        )
        title_counts = df["RawTitle"].value_counts().filter(pl.col("count") >= self.min_title_count)
        self.frequent_titles_: list[str] = sorted(title_counts["RawTitle"].to_list())
        df = self._map_title(df)

        self.title_ohe_mice_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.title_ohe_mice_.fit(df.select("Title").to_numpy())
        self.mice_ = IterativeImputer(random_state=0, max_iter=20)
        age_imp = np.clip(self.mice_.fit_transform(self._mice_matrix(df))[:, 0], 0.42, 80.0)
        df = df.with_columns(pl.Series("Age_imp", age_imp))

        self.ticket_stats_: dict[str, tuple[int, int]] = {}
        self.surname_stats_: dict[str, tuple[int, int]] = {}
        self.train_ids_: set[int] = set()
        self.train_y_map_: dict[int, tuple[int, bool]] = {}
        if self.use_oof_group_survival and y is not None:
            df_y = df.with_columns(pl.Series("_y", np.asarray(y, dtype=int)))
            self.train_ids_ = set(df["PassengerId"].to_list())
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
        df = extract_passenger_attributes(X)
        df = self._impute_fare_and_embarked(df)
        df = df.with_columns(
            (pl.col("Fare_clean") / pl.col("TicketGroupSize")).alias("FarePerPerson")
        )
        df = self._map_title(df)
        age_imp = np.clip(self.mice_.transform(self._mice_matrix(df))[:, 0], 0.42, 80.0)
        df = df.with_columns(pl.Series("Age_imp", age_imp))

        num_df, bin_df, cat_df = self._select_blocks(df)
        num_arr = num_df.to_numpy().astype(float)
        if self.scaler_ is not None:
            num_arr = self.scaler_.transform(num_arr)
        cat_arr = np.asarray(self.cat_ohe_.transform(cat_df.to_numpy()))
        return np.hstack([num_arr, bin_df.to_numpy().astype(float), cat_arr])

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return self.feature_names_out_


# %%
# Sanity check: verify output shapes, conditional Fare imputation, and grouped feature inventory
X_raw = train_full.drop("Survived")
y_raw = train_full["Survived"].to_numpy()
X_test_raw = test_full
ticket_groups = train_full["Ticket"].to_numpy()

sample_prep = TitanicPreprocessor(feature_set="engineered", scale_numeric=False).fit(X_raw, y_raw)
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
# ## Step 5: Modeling, ablation, nested CV & diagnostics (Strictly Inductive) <a id="step5"></a>
#
# ### 5.1. Unified model registry & baseline CV across 4 diverse families
# To avoid an ensemble of near-identical trees, we evaluate **7 models across 4 distinct families** from a single registry (`MODEL_SPECS`) that defines each model's baseline configuration, scaling policy, and small-data tuning grid:
# * **Linear:** `Logistic Regression` (L2 regularized, numeric scaling)
# * **Kernel:** `Calibrated SVC` (`CalibratedClassifierCV(SVC(kernel="rbf"), cv=5, ensemble=False)` with numeric scaling)
# * **Distance:** `K-Nearest Neighbors` (scaling only continuous features so binary indicators don't explode distances)
# * **Tree ensembles (unscaled):** `Random Forest`, `XGBoost`, `LightGBM`, `CatBoost`
#
# Every model is evaluated under two CV schemes:
# 1. **`RepeatedStratifiedKFold(5x10 = 50 folds)`:** every passenger is validated equally 10 times; mirrors the ~36% ticket overlap of `test.csv`.
# 2. **`StratifiedGroupKFold(5 folds, groups=Ticket)`:** zero ticket overlap between train and validation folds; measures strict generalization to unseen families.

# %%
@dataclass(frozen=True)
class ModelSpec:
    """Single source of truth for a model's name, family, scaling policy, and tuning grid."""

    name: str
    slug: str
    family: str
    scale_numeric: bool
    make_estimator: Callable[[], Any]
    param_grid: dict[str, list[Any]]


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        name="Logistic Regression",
        slug="lr",
        family="Linear",
        scale_numeric=True,
        make_estimator=lambda: LogisticRegression(max_iter=1000, C=1.0),
        param_grid={"clf__C": [0.1, 0.5, 1.0, 3.0]},
    ),
    ModelSpec(
        name="Calibrated SVC",
        slug="svc",
        family="Kernel",
        scale_numeric=True,
        make_estimator=lambda: CalibratedClassifierCV(
            SVC(C=1.0, kernel="rbf"), cv=5, ensemble=False
        ),
        param_grid={"clf__estimator__C": [0.5, 1.0, 3.0], "clf__estimator__gamma": ["scale", 0.05]},
    ),
    ModelSpec(
        name="K-Nearest Neighbors",
        slug="knn",
        family="Distance",
        scale_numeric=True,
        make_estimator=lambda: KNeighborsClassifier(n_neighbors=9),
        param_grid={"clf__n_neighbors": [7, 11, 15], "clf__weights": ["uniform", "distance"]},
    ),
    ModelSpec(
        name="Random Forest",
        slug="rf",
        family="Tree",
        scale_numeric=False,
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
)

MODEL_FAMILIES: dict[str, str] = {spec.name: spec.family for spec in MODEL_SPECS}


def build_pipeline(
    spec: ModelSpec,
    *,
    feature_set: str = "engineered",
    use_wcg: bool = False,
) -> Pipeline:
    """Wrap a ModelSpec estimator with a fold-isolated TitanicPreprocessor."""
    return Pipeline(
        [
            (
                "prep",
                TitanicPreprocessor(
                    feature_set=feature_set,
                    scale_numeric=spec.scale_numeric,
                    use_oof_group_survival=use_wcg,
                ),
            ),
            ("clf", spec.make_estimator()),
        ]
    )


# %%
rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=0)
sgkf = StratifiedGroupKFold(n_splits=5)

baseline_rows = []
for spec in MODEL_SPECS:
    pipe = build_pipeline(spec, feature_set="engineered", use_wcg=False)
    rskf_res = cross_validate(
        pipe,
        X_raw,
        y_raw,
        cv=rskf,
        scoring=["accuracy", "roc_auc", "neg_brier_score"],
        return_train_score=True,
        n_jobs=-1,
    )
    sgkf_res = cross_validate(
        pipe,
        X_raw,
        y_raw,
        cv=sgkf,
        groups=ticket_groups,
        scoring=["accuracy", "roc_auc"],
        n_jobs=-1,
    )
    baseline_rows.append(
        {
            "Model": spec.name,
            "Train Acc": round(float(rskf_res["train_accuracy"].mean()), 4),
            "RSKF Acc": round(float(rskf_res["test_accuracy"].mean()), 4),
            "RSKF SD": round(float(rskf_res["test_accuracy"].std()), 4),
            "RSKF AUC": round(float(rskf_res["test_roc_auc"].mean()), 4),
            "RSKF Brier": round(float(-rskf_res["test_neg_brier_score"].mean()), 4),
            "SGKF Acc": round(float(sgkf_res["test_accuracy"].mean()), 4),
            "Fit (s)": round(float(rskf_res["fit_time"].mean()), 2),
        }
    )

baseline_df = pl.DataFrame(baseline_rows).sort("RSKF Acc", descending=True)
baseline_df

# %%
plot_baseline_cv_comparison(baseline_df, MODEL_FAMILIES)

# %% [markdown]
# Adding `Logistic Regression` and `Calibrated SVC` pays off immediately: regularized linear and kernel models compete head-to-head with gradient boosted trees (~83% accuracy on both `RSKF` and `SGKF`), providing genuine architectural diversity for ensembling.
#
# ### 5.2. Systematic feature ablation study
# Instead of bundling multiple feature removals into an unverified leap, let's quantify each feature block on the exact same 5x10 `RepeatedStratifiedKFold` across 5 representative models (`Logistic Regression`, `Calibrated SVC`, `K-Nearest Neighbors`, `Random Forest`, `XGBoost`):
# 1. `raw_clean`: cleaned raw columns only (`Pclass`, `Sex`, `Age`, `LogFare`, `SibSp`, `Parch`, `Embarked`)
# 2. `plus_title_family`: adds `Title`, `Family_Size`, `IsAlone`, `FamilyGroup`
# 3. `plus_fare_ticket`: replaces raw `LogFare` with `LogFarePerPerson` + `TicketGroupSize`
# 4. `engineered`: adds `HasCabin`, `IsChild (<=12)`, `AgeMissing`, `Pclass_Sex`
# 5. `high_card_sparse`: adds high-cardinality `Deck_*` and `TicketPrefix_*` indicators to test whether sparse dummies help or hurt generalization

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
    "K-Nearest Neighbors",
    "Random Forest",
    "XGBoost",
]
specs_by_name = {spec.name: spec for spec in MODEL_SPECS}

ablation_rows = []
for label, fset in ablation_sets:
    row: dict[str, Any] = {"Feature Set": label}
    accs = []
    for m_name in ablation_models:
        pipe = build_pipeline(specs_by_name[m_name], feature_set=fset, use_wcg=False)
        res = cross_validate(pipe, X_raw, y_raw, cv=rskf, scoring="accuracy", n_jobs=-1)
        acc = float(res["test_score"].mean())
        row[m_name] = round(acc, 4)
        accs.append(acc)
    row["Mean Acc"] = round(float(np.mean(accs)), 4)
    ablation_rows.append(row)

ablation_df = pl.DataFrame(ablation_rows)
ablation_df

# %%
plot_ablation_progression(ablation_df, ablation_models)

# %% [markdown]
# The ablation confirms our design quantitatively:
# * Adding `Title` + `FamilyGroup` lifts every model immediately (most dramatically `Logistic Regression`, +2.2 pp).
# * Adding `FarePerPerson` + `TicketGroupSize` and `HasCabin` + `IsChild` + `Pclass_Sex` pushes `engineered` to the top mean accuracy across all 5 families.
# * Adding sparse `Deck_*` + `TicketPrefix_*` drops mean accuracy—especially for `Logistic Regression` and `K-Nearest Neighbors`—confirming that compact domain indicators (`HasCabin`, `TicketGroupSize`) strictly dominate high-cardinality one-hot expansions on $N = 891$.
#
# ### 5.3. Nested cross-validation, hyperparameter tuning & ensembling
# To obtain an **unbiased** estimate of tuned-model and ensemble performance, we run **true nested 5x5 cross-validation**:
# * Inside each outer training fold, `GridSearchCV` (inner 5-fold CV, `scoring="accuracy"`, `n_jobs=-1`) tunes each of the 7 pipelines over the small-data grids in `MODEL_SPECS`.
# * Tuned base pipelines, **Hard Voting**, **Soft Voting**, and **Stacking** (`StackingClassifier` with L2 `LogisticRegression` meta-learner) are evaluated strictly on the held-out outer fold.

# %%
def run_nested_cv_evaluation(
    X: pl.DataFrame,
    y: np.ndarray,
    *,
    use_wcg: bool = False,
) -> tuple[
    pl.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray], list[tuple[np.ndarray, Any]]
]:
    """Run unbiased 5x5 nested CV for all 7 models plus Hard Voting, Soft Voting, and Stacking."""
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    base_names = [spec.name for spec in MODEL_SPECS]
    all_names = [*base_names, "Hard Voting", "Soft Voting", "Stacking"]

    oof_probs: dict[str, np.ndarray] = {n: np.zeros(len(y), dtype=float) for n in all_names}
    oof_preds: dict[str, np.ndarray] = {n: np.zeros(len(y), dtype=int) for n in all_names}
    fold_soft_models: list[tuple[np.ndarray, Any]] = []

    t0 = time.perf_counter()
    for tr_idx, va_idx in outer_cv.split(X, y):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va = X[va_idx]
        tuned_estimators: list[tuple[str, Any]] = []

        for spec in MODEL_SPECS:
            pipe = build_pipeline(spec, feature_set="engineered", use_wcg=use_wcg)
            gs = GridSearchCV(pipe, spec.param_grid, cv=inner_cv, scoring="accuracy", n_jobs=-1)
            gs.fit(X_tr, y_tr)
            best_est = gs.best_estimator_
            tuned_estimators.append((spec.slug, best_est))
            prob = np.asarray(best_est.predict_proba(X_va))[:, 1]
            oof_probs[spec.name][va_idx] = prob
            oof_preds[spec.name][va_idx] = (prob >= 0.5).astype(int)

        # Ensembles fitted strictly on the outer training fold
        soft_vote = VotingClassifier(estimators=tuned_estimators, voting="soft")
        soft_vote.fit(X_tr, y_tr)
        soft_p = np.asarray(soft_vote.predict_proba(X_va))[:, 1]
        oof_probs["Soft Voting"][va_idx] = soft_p
        oof_preds["Soft Voting"][va_idx] = (soft_p >= 0.5).astype(int)
        fold_soft_models.append((va_idx, soft_vote))

        hard_p = (np.mean([oof_preds[n][va_idx] for n in base_names], axis=0) >= 0.5).astype(int)
        oof_preds["Hard Voting"][va_idx] = hard_p

        stack = StackingClassifier(
            estimators=tuned_estimators,
            final_estimator=LogisticRegression(C=0.5, max_iter=1000),
            cv=inner_cv,
            n_jobs=-1,
        )
        stack.fit(X_tr, y_tr)
        stack_p = np.asarray(stack.predict_proba(X_va))[:, 1]
        oof_probs["Stacking"][va_idx] = stack_p
        oof_preds["Stacking"][va_idx] = (stack_p >= 0.5).astype(int)

    elapsed = time.perf_counter() - t0
    print(f"Nested 5x5 CV completed in {elapsed:.1f}s (use_wcg={use_wcg}).")

    rows = []
    for name in all_names:
        acc = float(accuracy_score(y, oof_preds[name]))
        auc = None if name == "Hard Voting" else float(roc_auc_score(y, oof_probs[name]))
        brier = None if name == "Hard Voting" else float(brier_score_loss(y, oof_probs[name]))
        rows.append(
            {
                "Model": name,
                "Nested OOF Acc": round(acc, 4),
                "Nested OOF AUC": round(auc, 4) if auc is not None else None,
                "Nested OOF Brier": round(brier, 4) if brier is not None else None,
            }
        )
    summary = pl.DataFrame(rows).sort("Nested OOF Acc", descending=True)
    return summary, oof_probs, oof_preds, fold_soft_models


# %%
inductive_summary, ind_oof_probs, ind_oof_preds, ind_fold_models = run_nested_cv_evaluation(
    X_raw, y_raw, use_wcg=False
)
inductive_summary

# %% [markdown]
# **Nested-CV takeaway:** Under unbiased outer folds, the top single models (`Random Forest` and `LightGBM`, `83.1%`) and `Soft Voting` (`82.7%`, within 3 passengers on $N = 891$) sit tightly clustered around ~83% accuracy. `Soft Voting` pairs strong ranking (`0.867` AUC) and probability calibration (`0.124` Brier) with lower variance across all 4 architectural families, making it the cleanest ensemble to diagnose in Step 5.4.
#
# ### 5.4. Out-of-fold interpretability & error analysis
# Before adding any new signal, let's inspect **which raw columns drive the inductive Soft Voting ensemble** (via OOF permutation importance across outer validation folds), check **probability calibration and threshold sensitivity**, and locate **where errors concentrate**.

# %%
# OOF permutation importance on held-out outer folds (active inputs to the inductive pipeline)
raw_eval_cols = [c for c in X_raw.columns if c not in ("PassengerId", "Ticket")]
perm_scores: dict[str, list[float]] = {col: [] for col in raw_eval_cols}
rng_perm = np.random.default_rng(0)

for va_idx, model in ind_fold_models:
    X_va = X_raw[va_idx]
    y_va = y_raw[va_idx]
    base_acc = float(accuracy_score(y_va, model.predict(X_va)))
    for col in raw_eval_cols:
        drops = []
        col_vals = X_va[col].to_list()
        for _ in range(10):
            shuffled = [col_vals[i] for i in rng_perm.permutation(len(col_vals))]
            X_perm = X_va.with_columns(pl.Series(col, shuffled, dtype=X_va.schema[col]))
            drops.append(base_acc - float(accuracy_score(y_va, model.predict(X_perm))))
        perm_scores[col].append(float(np.mean(drops)))

perm_df = pl.DataFrame(
    {
        "Raw Column": raw_eval_cols,
        "Mean Acc Drop": [float(np.mean(perm_scores[c])) for c in raw_eval_cols],
        "SD Across Folds": [float(np.std(perm_scores[c])) for c in raw_eval_cols],
    }
).sort("Mean Acc Drop", descending=True)

plot_permutation_importance(perm_df)

# %%
soft_prob = ind_oof_probs["Soft Voting"]
soft_pred = ind_oof_preds["Soft Voting"]
plot_oof_diagnostics(y_raw, soft_prob, soft_pred)

# %%
# OOF subgroup error analysis: where do the remaining errors concentrate?
error_df = train_df.with_columns(
    pl.Series("OOF_Prob", soft_prob),
    pl.Series("OOF_Pred", soft_pred),
    (pl.Series("OOF_Pred", soft_pred) != pl.col("Survived")).cast(pl.Int64).alias("IsError"),
    pl.when(pl.col("Age").is_not_null() & (pl.col("Age") <= 12))
    .then(pl.lit("Child (<=12)"))
    .otherwise(pl.lit("Adult / Missing Age"))
    .alias("AgeBucket"),
)
subgroup_errors = (
    error_df.group_by("Sex", "Pclass", "AgeBucket")
    .agg(
        pl.len().alias("Count"),
        pl.col("Survived").mean().round(3).alias("True Survival"),
        pl.col("OOF_Prob").mean().round(3).alias("Mean Pred Prob"),
        pl.col("IsError").sum().alias("Errors"),
        (1.0 - pl.col("IsError").mean()).round(3).alias("Accuracy"),
    )
    .sort("Errors", descending=True)
)
subgroup_errors

# %% [markdown]
# **Error analysis takeaways:**
# * `Sex`, `Name` (via `Title`), `Pclass`, `SibSp`, and `Age` drive the largest OOF accuracy drops when permuted, while `Soft Voting` achieves well-calibrated probabilities (`Brier = 0.124`). Notice that the threshold curve's noisy edge peak at `t = 0.69` illustrates why tuning a hard threshold directly on $N = 891$ OOF predictions risks overfitting; keeping `t = 0.50` preserves calibrated probabilities and matches the population survival rate.
# * More than 60% of all remaining errors (96 of 154) concentrate in just **two high-uncertainty subgroups**: **3rd-class adult/missing-age women** (48 errors; true survival `50.4%`) and **1st-class adult/missing-age men** (48 errors; true survival `35.3%`). Individual features alone struggle to separate which 3rd-class mothers or 1st-class men survived—which motivates Step 6.

# %% [markdown]
# ## Step 6: Domain deep-dive — out-of-fold group survival (`WCG`) & submission <a id="step6"></a>
#
# ### 6.1. Adding leakage-free Woman-Child-Group survival (`WCG_Survival`)
# Families and ticket-mates aboard the Titanic often reached lifeboats—or were trapped below deck—**together**. As seen in Step 4.2, **152 of 418 test passengers (36.4%)** share a `Ticket` with at least one labeled training passenger, closely matching the ticket overlap inside 5-fold stratified CV.
#
# Inside `TitanicPreprocessor(use_oof_group_survival=True)`, we compute the empirical survival rate of other women and boys (`Sex == female` or `Title == Master`) sharing the same `Ticket` (falling back to `Surname`), **strictly inside each CV training fold**:
# * On **training rows**, each passenger's own label is subtracted out (leave-one-out).
# * On **validation and test rows**, only the current training fold's labels are consulted; passengers with no woman/child group-mate in the training fold receive a neutral `0.5`.
#
# To be fully transparent about the **inductive vs. shared-ticket trade-off**, we reuse the inductive scores from `baseline_df` and evaluate **Group-Aware (`engineered + OOF WCG`)** side by side on **both** `RepeatedStratifiedKFold` (matching Titanic's shared-ticket test split) and `StratifiedGroupKFold` (strict unseen-ticket generalization).

# %%
ind_lookup = {
    str(model): (float(rskf_acc), float(sgkf_acc))
    for model, rskf_acc, sgkf_acc in baseline_df.select("Model", "RSKF Acc", "SGKF Acc").iter_rows()
}

compare_rows = []
for spec in MODEL_SPECS:
    wcg_pipe = build_pipeline(spec, feature_set="engineered", use_wcg=True)
    wcg_rskf = float(
        cross_validate(wcg_pipe, X_raw, y_raw, cv=rskf, scoring="accuracy", n_jobs=-1)[
            "test_score"
        ].mean()
    )
    wcg_sgkf = float(
        cross_validate(
            wcg_pipe, X_raw, y_raw, cv=sgkf, groups=ticket_groups, scoring="accuracy", n_jobs=-1
        )["test_score"].mean()
    )
    ind_rskf, ind_sgkf = ind_lookup[spec.name]
    compare_rows.append(
        {
            "Model": spec.name,
            "Inductive RSKF": round(ind_rskf, 4),
            "Group-Aware RSKF": round(wcg_rskf, 4),
            "RSKF Delta": round(wcg_rskf - ind_rskf, 4),
            "Inductive SGKF": round(ind_sgkf, 4),
            "Group-Aware SGKF": round(wcg_sgkf, 4),
        }
    )

wcg_compare_df = pl.DataFrame(compare_rows).sort("Group-Aware RSKF", descending=True)
wcg_compare_df

# %% [markdown]
# That comparison illustrates the exact pragmatic trade-off:
# * On **Titanic's actual regime** (`RSKF`, where ~36% of validation rows share a ticket with training—just like `test.csv`), adding fold-isolated `WCG_Survival` lifts **every single model by +0.6 to +1.7 pp**.
# * On **strictly unseen tickets** (`SGKF`, 0% ticket overlap), the purely inductive `engineered` pipeline remains the safer baseline because models cannot lean on ticket-mate survival.
#
# ### 6.2. Final nested-CV verification & submission generation
# Let's run unbiased nested 5x5 CV for the Group-Aware ensemble, compare both ensembles side by side, refit the final tuned Soft Voting ensemble on all 891 passengers, and write `../output/submission.csv`.

# %%
wcg_summary, wcg_oof_probs, wcg_oof_preds, _ = run_nested_cv_evaluation(X_raw, y_raw, use_wcg=True)
wcg_summary

# %%
# Side-by-side summary of Inductive vs. Group-Aware nested-CV ensemble results
ensemble_names = ("Hard Voting", "Soft Voting", "Stacking")
ensemble_comparison = pl.DataFrame(
    {
        "Ensemble": list(ensemble_names),
        "Inductive Nested Acc": [
            round(float(accuracy_score(y_raw, ind_oof_preds[name])), 4) for name in ensemble_names
        ],
        "Inductive Brier": [
            None
            if name == "Hard Voting"
            else round(float(brier_score_loss(y_raw, ind_oof_probs[name])), 4)
            for name in ensemble_names
        ],
        "Group-Aware Nested Acc": [
            round(float(accuracy_score(y_raw, wcg_oof_preds[name])), 4) for name in ensemble_names
        ],
        "Group-Aware Brier": [
            None
            if name == "Hard Voting"
            else round(float(brier_score_loss(y_raw, wcg_oof_probs[name])), 4)
            for name in ensemble_names
        ],
    }
)
ensemble_comparison

# %% [markdown]
# **Final model choice:** Adding fold-isolated `WCG_Survival` lifts every ensemble by **+2.1 to +2.8 pp** on nested CV. Although `Calibrated SVC` (`85.3%`) and `Hard Voting` (`85.2%`) edge `Soft Voting` (`84.9%`) by 3-4 passengers on discrete OOF accuracy, **Group-Aware Soft Voting** ties for the **lowest Brier score (`0.114`)** and **leads all ensembles on ROC-AUC (`0.883`)** while averaging calibrated probabilities across all 4 model families—reducing single-split variance on the 418-row test set.

# %%
# Fit final tuned Group-Aware Soft Voting ensemble on all 891 labeled passengers
final_inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
final_estimators: list[tuple[str, Any]] = []
tuned_rows: list[dict[str, Any]] = []

for spec in MODEL_SPECS:
    pipe = build_pipeline(spec, feature_set="engineered", use_wcg=True)
    gs = GridSearchCV(pipe, spec.param_grid, cv=final_inner_cv, scoring="accuracy", n_jobs=-1)
    gs.fit(X_raw, y_raw)
    final_estimators.append((spec.slug, gs.best_estimator_))
    clean_params = ", ".join(f"{k.split('__')[-1]}={v}" for k, v in sorted(gs.best_params_.items()))
    tuned_rows.append(
        {
            "Model": spec.name,
            "Family": spec.family,
            "5-Fold CV Acc": round(float(gs.best_score_), 4),
            "Selected Hyperparameters": clean_params,
        }
    )

final_ensemble = VotingClassifier(estimators=final_estimators, voting="soft")
final_ensemble.fit(X_raw, y_raw)

test_probs = np.asarray(final_ensemble.predict_proba(X_test_raw))[:, 1]
test_pred_arr = (test_probs >= 0.5).astype(int)

output_dir = Path("../output")
output_dir.mkdir(parents=True, exist_ok=True)
submission_path = output_dir / "submission.csv"
submit = pl.DataFrame({"PassengerId": X_test_raw["PassengerId"], "Survived": test_pred_arr})
submit.write_csv(submission_path)

print(
    f"Saved {len(submit)} predictions to {submission_path} | "
    f"Train survival: {float(y_raw.mean()):.1%} vs. Predicted test survival: "
    f"{float(test_pred_arr.mean()):.1%} ({int(test_pred_arr.sum())} survived, "
    f"{int((test_pred_arr == 0).sum())} perished)"
)
pl.DataFrame(tuned_rows).sort("5-Fold CV Acc", descending=True)

# %% [markdown]
# ## Conclusions & Changelog <a id="conclusions"></a>
#
# ### Key pragmatic takeaways
# 1. **Pipeline discipline beats intuition:** moving all learned preprocessing inside scikit-learn `Pipeline`s and evaluating tuned ensembles with true nested CV eliminates both fold leakage and hyperparameter selection bias.
# 2. **Domain structure outperforms sparse expansion:** replacing high-cardinality `Ticket_*` and `Deck_*` one-hot columns with `FarePerPerson`, `TicketGroupSize`, `HasCabin`, `IsChild (<=12)`, `FamilyGroup`, and readable `Title` indicators improves accuracy across linear, kernel, distance, and tree models alike.
# 3. **Know your evaluation regime:** comparing `RepeatedStratifiedKFold` against `StratifiedGroupKFold` exposes the exact trade-off between strictly inductive generalization (~83% nested CV) and fold-isolated Woman-Child-Group survival (~85% nested CV on Titanic's 36.4% shared-ticket split).
#
# ### Changelog
# * **v5:** Extracted ~1,550 lines of Matplotlib theme, figure builders, and stats helpers into [`titanic_helpers/`](./titanic_helpers/) to keep the notebook focused on analysis and modeling; unified all 7 models, scaling policies, and tuning grids into `MODEL_SPECS` with consistent human-readable names across tables and charts; made `FEATURE_SETS` declarative and reused `baseline_df` in Step 6.1; configured Polars HTML display without column/row clipping, replaced `describe()` dumps with a compact schema summary, added an upfront *Results at a Glance* box and missing section takeaways, and reframed diff-style prose as standalone design rationale.
# * **v4:**
#   * **Leakage-free pipeline:** Replaced pre-CV transforms, `IsolationForest` pruning, and `encode_dummies` with `TitanicPreprocessor` (`OneHotEncoder(handle_unknown="ignore")`, conditional `(Pclass, Embarked)` `Fare` imputation, `FarePerPerson`, `TicketGroupSize`, `HasCabin`, `IsChild (<=12)`, `AgeMissing`, `FamilyGroup`, targeted numeric scaling).
#   * **Rigorous EDA & shift checks:** Replaced bin-biased JSD and unequal-$N$ $\chi^2$ cells with adversarial validation, KS tests, and scale-invariant effect sizes (ANOVA $\eta^2$, Cramér's $V$).
#   * **Modeling & diagnostics:** Added `Logistic Regression` and `Calibrated SVC` alongside trees and KNN; adopted 5x10 `RepeatedStratifiedKFold`, `StratifiedGroupKFold`, systematic feature ablation, true nested 5x5 CV, `StackingClassifier`, OOF permutation importance, calibration/threshold/error diagnostics, and fold-isolated Woman-Child-Group survival; removed global warning suppression and fixed font warnings.
# * **v3:** Migrated data manipulation and feature engineering from `pandas` to `polars`.
# * **v2:** Modernized for Python 3.14; replaced sample-vector JSD with bootstrap histogram/PMF JSD; fixed 1-way ANOVA (`Continuous ~ C(Group)`) and $\chi^2$ categorical analysis; added `IterativeImputer` (MICE), `Pipeline(StandardScaler(), ...)`, and `StratifiedShuffleSplit`.
# * **v1:** Initial submission.
#
# *Comments and critical feedback are always welcome.*
