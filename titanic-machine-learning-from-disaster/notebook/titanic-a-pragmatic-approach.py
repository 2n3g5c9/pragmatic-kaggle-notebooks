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
# > Not intended to be read by the absolute beginner.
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
# ### 3.1. Import libraries & visualization theme
# **Data manipulation** is `polars`-based, **visualization** is `matplotlib`/`seaborn`-based, and **modeling** combines `scikit-learn` with `xgboost`, `lightgbm`, and `catboost`. Warnings remain enabled (no global suppression) so convergence or API issues surface immediately.

# %%
import sys
import time
from collections.abc import Mapping, Sequence
from typing import Any

import catboost
import IPython
import lightgbm as lgb
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import scipy as sp
import seaborn as sns
import sklearn
import xgboost
from catboost import CatBoostClassifier
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, PercentFormatter
from scipy.stats import chi2_contingency, ks_2samp
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)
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
from xgboost import XGBClassifier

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

# %%
# Crisp Modern Editorial design system & reusable plotting helpers
COLORS = {
    "canvas": "#FFFFFF",
    "surface": "#F8FAFC",
    "track": "#F1F5F9",
    "grid": "#EEF2F6",
    "spine": "#CBD5E1",
    "muted": "#64748B",
    "slate": "#334155",
    "ink": "#0F172A",
    "train": "#1D4ED8",
    "train_soft": "#DBEAFE",
    "test": "#B45309",
    "test_soft": "#FEF3C7",
    "survived": "#0F766E",
    "survived_soft": "#CCFBF1",
    "perished": "#94A3B8",
    "perished_dark": "#475569",
    "missing": "#DC2626",
    "present": "#F1F5F9",
    "accent": "#4F46E5",
}

CORR_CMAP = LinearSegmentedColormap.from_list(
    "editorial_diverging",
    ["#B91C1C", "#F87171", "#F8FAFC", "#5EEAD4", "#0F766E"],
)
CONFUSION_CMAP = LinearSegmentedColormap.from_list(
    "editorial_cobalt",
    ["#F8FAFC", "#DBEAFE", "#93C5FD", "#3B82F6", "#1D4ED8"],
)

SURVIVAL_LABELS = {0: "Did not survive", 1: "Survived"}
EMBARKED_LABELS = {"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}
SEX_LABELS = {"male": "Male", "female": "Female"}
PCLASS_LABELS = {1: "1st Class", 2: "2nd Class", 3: "3rd Class"}
MODEL_LABELS = {
    "XGBoost": "XGBoost",
    "LogisticRegression": "Logistic Regression",
    "LightGBM": "LightGBM",
    "CatBoost": "CatBoost",
    "RandomForest": "Random Forest",
    "CalibratedSVC": "Calibrated SVC",
    "KNeighbors": "K-Nearest Neighbors",
}
MODEL_FAMILIES = {
    "XGBoost": "Tree",
    "LogisticRegression": "Linear",
    "LightGBM": "Tree",
    "CatBoost": "Tree",
    "RandomForest": "Tree",
    "CalibratedSVC": "Kernel",
    "KNeighbors": "Distance",
}

sns.set_theme(
    style="white",
    rc={
        "figure.facecolor": COLORS["canvas"],
        "axes.facecolor": COLORS["canvas"],
        "figure.dpi": 200,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.22,
        "figure.figsize": (10.8, 4.4),
        "font.family": "sans-serif",
        "font.sans-serif": ["SF Pro Text", "Inter", "IBM Plex Sans", "Arial", "DejaVu Sans"],
        "text.color": COLORS["ink"],
        "axes.labelcolor": COLORS["slate"],
        "axes.titlecolor": COLORS["ink"],
        "axes.titlesize": 10.2,
        "axes.titleweight": "semibold",
        "axes.titlepad": 10,
        "axes.labelsize": 9.3,
        "axes.labelweight": "medium",
        "axes.labelpad": 8,
        "xtick.labelsize": 8.9,
        "ytick.labelsize": 8.9,
        "xtick.color": COLORS["slate"],
        "ytick.color": COLORS["slate"],
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 6,
        "ytick.major.pad": 6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": COLORS["spine"],
        "axes.linewidth": 0.75,
        "axes.axisbelow": True,
        "grid.color": COLORS["grid"],
        "grid.linewidth": 0.7,
        "grid.alpha": 1.0,
        "legend.frameon": False,
        "legend.fontsize": 8.8,
        "legend.title_fontsize": 8.8,
    },
)


def style_ax(
    ax: Axes,
    *,
    grid_axis: str | None = "y",
    hide_left: bool = False,
    hide_bottom: bool = False,
) -> Axes:
    """Apply crisp editorial spine and whisper-light grid styling to an Axes."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(not hide_left)
    ax.spines["bottom"].set_visible(not hide_bottom)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(COLORS["spine"])
        ax.spines[side].set_linewidth(0.75)
    ax.set_axisbelow(True)
    ax.grid(False)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, color=COLORS["grid"], linewidth=0.7, alpha=1.0)
    return ax


def add_figure_header(
    fig: Figure,
    title: str,
    subtitle: str | None = None,
    *,
    legend_handles: Sequence[Artist] | None = None,
    legend_ncol: int | None = None,
    left: float = 0.012,
    extra_top_in: float = 0.0,
) -> None:
    """Reserve a uniform inch-scaled editorial header band (title, subtitle, optional legend)."""
    _, fig_h = fig.get_size_inches()
    has_sub = bool(subtitle)
    has_leg = bool(legend_handles)

    header_in = 0.42 + (0.28 if has_sub else 0.0) + (0.30 if has_leg else 0.0) + extra_top_in
    body_top = max(0.55, 1.0 - header_in / fig_h)

    engine = fig.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        engine.set(rect=(0.0, 0.0, 1.0, body_top))

    title_y = 1.0 - 0.04 / fig_h
    fig.text(
        left,
        title_y,
        title,
        ha="left",
        va="top",
        fontsize=13.2,
        fontweight="bold",
        color=COLORS["ink"],
    )

    cursor_y = title_y - 0.29 / fig_h
    if subtitle:
        fig.text(
            left,
            cursor_y,
            subtitle,
            ha="left",
            va="top",
            fontsize=9.3,
            fontweight="normal",
            color=COLORS["muted"],
        )
        cursor_y -= 0.25 / fig_h

    if legend_handles:
        fig.legend(
            handles=list(legend_handles),
            loc="upper left",
            bbox_to_anchor=(left - 0.004, cursor_y),
            ncol=legend_ncol or len(legend_handles),
            handlelength=1.25,
            handletextpad=0.5,
            columnspacing=1.4,
            borderaxespad=0.0,
            fontsize=8.8,
        )


def plot_survival_rate_ax(
    ax: Axes,
    dataset: pl.DataFrame,
    feature: str,
    *,
    order: Sequence[Any] | None = None,
    labels: Mapping[Any, str] | None = None,
    title: str | None = None,
    show_ylabel: bool = True,
) -> float:
    """Plot survival rate with capless 95% bootstrap CI whiskers and sample counts."""
    valid = dataset.select(feature, "Survived").drop_nulls()
    cats = list(order) if order is not None else sorted(valid[feature].unique().to_list())
    stats = valid.group_by(feature).agg(
        pl.col("Survived").mean().alias("mean"),
        pl.len().alias("count"),
    )
    means_map = {cat: float(mean) for cat, mean in stats.select(feature, "mean").iter_rows()}
    counts_map = {cat: int(cnt) for cat, cnt in stats.select(feature, "count").iter_rows()}
    baseline = float(valid.select(pl.col("Survived").mean()).item())

    bar_colors = [
        COLORS["survived"] if means_map.get(c, 0.0) >= baseline else COLORS["perished"]
        for c in cats
    ]
    bar_width = 0.42 if len(cats) <= 2 else (0.50 if len(cats) == 3 else 0.58)

    sns.barplot(
        data=valid.to_dict(as_series=False),
        x=feature,
        y="Survived",
        order=cats,
        hue=feature,
        hue_order=cats,
        palette=bar_colors,
        saturation=1.0,
        legend=False,
        errorbar=("ci", 95),
        seed=0,
        err_kws={"color": COLORS["ink"], "linewidth": 1.7, "alpha": 0.58},
        capsize=0,
        width=bar_width,
        edgecolor=COLORS["canvas"],
        linewidth=0.6,
        ax=ax,
    )

    ci_tops: dict[int, float] = {}
    for line in ax.lines:
        xdata = np.asarray(line.get_xdata(), dtype=float)
        ydata = np.asarray(line.get_ydata(), dtype=float)
        if xdata.size == 0 or not np.any(np.isfinite(xdata)) or not np.any(np.isfinite(ydata)):
            continue
        idx = round(float(np.nanmean(xdata)))
        if 0 <= idx < len(cats):
            ci_tops[idx] = max(ci_tops.get(idx, 0.0), float(np.nanmax(ydata)))

    ax.axhline(
        baseline,
        color=COLORS["muted"],
        linestyle=(0, (4, 3)),
        linewidth=1.0,
        alpha=0.85,
        zorder=1,
    )

    for idx, cat in enumerate(cats):
        rate = means_map.get(cat, 0.0)
        top = max(rate, ci_tops.get(idx, rate))
        label_y = min(top + 0.025, 1.07)
        if baseline - 0.07 < label_y < baseline + 0.02:
            label_y = baseline + 0.028
        ax.text(
            idx,
            label_y,
            f"{rate:.1%}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="semibold" if rate >= baseline else "medium",
            color=COLORS["ink"] if rate >= baseline else COLORS["slate"],
            zorder=5,
        )

    tick_labels = [
        f"{labels[c] if labels and c in labels else c}\n(n={counts_map.get(c, 0):,})" for c in cats
    ]
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(tick_labels)
    ax.set_ylim(0, 1.16)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_xlabel("")
    ax.set_ylabel("Survival rate (95% CI)" if show_ylabel else "")
    ax.set_title(title or feature, loc="left", pad=9, color=COLORS["slate"])
    style_ax(ax, grid_axis="y", hide_left=True)
    return baseline


def plot_survival_distributions(
    dataset: pl.DataFrame,
    feature: str,
    *,
    xlabel: str | None = None,
) -> None:
    """Compare a continuous feature's normalized density by survival status on a single canvas."""
    valid = dataset.select(feature, "Survived").drop_nulls()
    perished_vals = valid.filter(pl.col("Survived") == 0)[feature].to_numpy()
    survived_vals = valid.filter(pl.col("Survived") == 1)[feature].to_numpy()
    med_perished = float(np.median(perished_vals))
    med_survived = float(np.median(survived_vals))

    fig, ax = plt.subplots(figsize=(10.6, 4.3), constrained_layout=True)

    # Highlight non-monotonic child-survival regime when plotting Age
    if feature == "Age":
        ax.axvspan(0, 12, color=COLORS["survived_soft"], alpha=0.42, zorder=0)
        ax.axvline(12, color=COLORS["survived"], linestyle=":", linewidth=1.0, alpha=0.75, zorder=2)

    sns.kdeplot(
        perished_vals,
        ax=ax,
        color=COLORS["perished_dark"],
        fill=True,
        alpha=0.14,
        linewidth=2.0,
        bw_adjust=0.85,
        clip=(0, None),
        zorder=3,
    )
    sns.kdeplot(
        survived_vals,
        ax=ax,
        color=COLORS["survived"],
        fill=True,
        alpha=0.18,
        linewidth=2.2,
        bw_adjust=0.85,
        clip=(0, None),
        zorder=4,
    )

    ax.axvline(
        med_survived,
        color=COLORS["muted"],
        linestyle=(0, (4, 3)),
        linewidth=1.0,
        alpha=0.85,
        zorder=2,
    )

    ymax = ax.get_ylim()[1]
    ax.set_ylim(0, ymax * 1.16)
    top_y = ax.get_ylim()[1]

    if feature == "Age":
        child_rate = float(
            valid.filter(pl.col("Age") <= 12).select(pl.col("Survived").mean()).item()
        )
        ya_rate = float(
            valid.filter((pl.col("Age") >= 19) & (pl.col("Age") <= 26))
            .select(pl.col("Survived").mean())
            .item()
        )
        ax.text(
            6.0,
            top_y * 0.94,
            f"Children (≤12)\n{child_rate:.1%} survived",
            ha="center",
            va="top",
            fontsize=8.4,
            fontweight="semibold",
            color=COLORS["survived"],
        )
        ax.text(
            med_survived + 1.4,
            top_y * 0.94,
            f"Identical medians ({med_survived:.0f} yr)\n"
            f"Young adults 19\u201326: {ya_rate:.1%} survived",
            ha="left",
            va="top",
            fontsize=8.3,
            color=COLORS["muted"],
        )
        ax.set_xlim(0, 82)
    else:
        ax.text(
            med_survived,
            top_y * 0.94,
            f"  Medians: {med_perished:.1f} vs. {med_survived:.1f}",
            ha="left",
            va="top",
            fontsize=8.4,
            color=COLORS["muted"],
        )

    ax.set_xlabel(f"{xlabel or feature} (years)" if feature == "Age" else (xlabel or feature))
    ax.set_ylabel("Normalized density")
    style_ax(ax, grid_axis="y", hide_left=True)

    handles = [
        Line2D(
            [0],
            [0],
            color=COLORS["survived"],
            linewidth=2.2,
            label=f"Survived (n = {len(survived_vals):,})",
        ),
        Line2D(
            [0],
            [0],
            color=COLORS["perished_dark"],
            linewidth=2.0,
            label=f"Did not survive (n = {len(perished_vals):,})",
        ),
    ]
    add_figure_header(
        fig,
        f"{xlabel or feature} Alone Masks a Sharp Child-Survival Advantage"
        if feature == "Age"
        else f"{xlabel or feature} Density by Survival Status",
        (
            "Overlaid kernel densities by outcome · "
            "Identical medians hide the ≤12 spike and 19\u201326 dip"
        )
        if feature == "Age"
        else "Overlaid normalized kernel density estimates by survival outcome",
        legend_handles=handles,
    )


def pairwise_corr(dataset: pl.DataFrame, columns: Sequence[str]) -> pl.DataFrame:
    """Compute a pairwise Pearson correlation matrix ignoring nulls per pair."""
    pairs = [(row, col) for row in columns for col in columns]
    values = dataset.select([pl.corr(row, col).alias(f"{row}__{col}") for row, col in pairs]).row(0)
    lookup = dict(zip(pairs, values, strict=True))
    return pl.DataFrame(
        {
            "feature": list(columns),
            **{col: [float(lookup[(row, col)]) for row in columns] for col in columns},
        }
    )


def cramers_v(dataset: pl.DataFrame, col_a: str, col_b: str) -> float:
    """Compute Cramer's V effect size (0..1) for two categorical or discrete columns."""
    valid = dataset.select(col_a, col_b).drop_nulls()
    rows = sorted(valid[col_a].unique().to_list())
    cols = sorted(valid[col_b].unique().to_list())
    counts = {
        (r, c): int(cnt)
        for r, c, cnt in valid.group_by(col_a, col_b).len().select(col_a, col_b, "len").iter_rows()
    }
    table = np.array([[counts.get((r, c), 0) for c in cols] for r in rows], dtype=float)
    chi2 = float(chi2_contingency(table, correction=False).statistic)
    n = float(table.sum())
    denom = n * max(min(table.shape) - 1, 1)
    return float(np.sqrt(chi2 / denom)) if denom > 0 else 0.0


def eta_squared(dataset: pl.DataFrame, group_col: str, value_col: str) -> float:
    """Compute one-way ANOVA effect size (eta-squared = SS_between / SS_total)."""
    valid = dataset.select(group_col, value_col).drop_nulls()
    grand_mean = float(valid.select(pl.col(value_col).mean()).item())
    ss_total = float(valid.select(((pl.col(value_col) - grand_mean) ** 2).sum()).item())
    if ss_total == 0.0:
        return 0.0
    group_stats = valid.group_by(group_col).agg(
        pl.len().alias("n"),
        pl.col(value_col).mean().alias("mu"),
    )
    ss_between = float(
        group_stats.select((pl.col("n") * (pl.col("mu") - grand_mean) ** 2).sum()).item()
    )
    return ss_between / ss_total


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
train_df.describe()

# %%
test_df.describe()

# %%
# Missing data summary across Train and Test side by side
feature_cols_raw = [c for c in test_df.columns if c != "PassengerId"]
missing_summary = pl.DataFrame(
    {
        "Feature": feature_cols_raw,
        "Train Nulls": [int(train_df[c].null_count()) for c in feature_cols_raw],
        "Train %": [
            round(int(train_df[c].null_count()) / len(train_df) * 100, 2) for c in feature_cols_raw
        ],
        "Test Nulls": [int(test_df[c].null_count()) for c in feature_cols_raw],
        "Test %": [
            round(int(test_df[c].null_count()) / len(test_df) * 100, 2) for c in feature_cols_raw
        ],
    }
)
display_missing = missing_summary.filter((pl.col("Train Nulls") > 0) | (pl.col("Test Nulls") > 0))
print("Columns with missing values:")
print(display_missing)

incomplete_rows = (
    missing_summary.filter((pl.col("Train Nulls") > 0) | (pl.col("Test Nulls") > 0))
    .with_columns(
        (pl.col("Train Nulls") / len(train_df)).alias("train_rate"),
        (pl.col("Test Nulls") / len(test_df)).alias("test_rate"),
    )
    .with_columns(pl.max_horizontal("train_rate", "test_rate").alias("max_rate"))
    .sort("max_rate", descending=True)
)
n_complete = len(feature_cols_raw) - len(incomplete_rows)

fig, ax = plt.subplots(figsize=(10.5, 3.8), constrained_layout=True)
y_pos = np.arange(len(incomplete_rows))
bar_h = 0.30
feats = incomplete_rows["Feature"].to_list()
tr_rates = incomplete_rows["train_rate"].to_numpy()
te_rates = incomplete_rows["test_rate"].to_numpy()
tr_cnts = incomplete_rows["Train Nulls"].to_list()
te_cnts = incomplete_rows["Test Nulls"].to_list()

# Whisper-light 100% background tracks
ax.barh(y_pos - bar_h / 2 - 0.02, np.ones_like(tr_rates), height=bar_h, color=COLORS["track"])
ax.barh(y_pos + bar_h / 2 + 0.02, np.ones_like(te_rates), height=bar_h, color=COLORS["track"])

ax.barh(
    y_pos - bar_h / 2 - 0.02,
    tr_rates,
    height=bar_h,
    color=COLORS["train"],
    linewidth=0,
    zorder=3,
)
ax.barh(
    y_pos + bar_h / 2 + 0.02,
    te_rates,
    height=bar_h,
    color=COLORS["test"],
    linewidth=0,
    zorder=3,
)

for idx, (tr_r, te_r, tr_c, te_c) in enumerate(
    zip(tr_rates, te_rates, tr_cnts, te_cnts, strict=True)
):
    tr_txt = f"{tr_r:.1%}  ({tr_c:,})" if tr_c > 0 else "0%"
    te_txt = f"{te_r:.1%}  ({te_c:,})" if te_c > 0 else "0%"
    ax.text(
        tr_r + 0.014,
        idx - bar_h / 2 - 0.02,
        tr_txt,
        ha="left",
        va="center",
        fontsize=8.5,
        fontweight="semibold" if tr_c > 0 else "normal",
        color=COLORS["train"] if tr_c > 0 else COLORS["muted"],
    )
    ax.text(
        te_r + 0.014,
        idx + bar_h / 2 + 0.02,
        te_txt,
        ha="left",
        va="center",
        fontsize=8.5,
        fontweight="semibold" if te_c > 0 else "normal",
        color=COLORS["test"] if te_c > 0 else COLORS["muted"],
    )

ax.set_yticks(y_pos)
ax.set_yticklabels(feats, fontweight="medium", color=COLORS["ink"])
ax.invert_yaxis()
ax.set_xlim(0, 1.02)
ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
ax.set_xlabel("Share of missing rows")
style_ax(ax, grid_axis="x", hide_bottom=True)

add_figure_header(
    fig,
    "Missingness Profiles Match Closely Across Splits",
    (
        f"Features with missing values in Train (n = {len(train_df):,}) vs. "
        f"Test (n = {len(test_df):,}) · All {n_complete} other features are 100% complete"
    ),
    legend_handles=[
        Patch(facecolor=COLORS["train"], label=f"Train (n = {len(train_df):,})"),
        Patch(facecolor=COLORS["test"], label=f"Test (n = {len(test_df):,})"),
    ],
)

# %% [markdown]
# Missingness profiles match closely across splits: `Cabin` is missing for ~77-78% of passengers, `Age` for ~20%, `Embarked` for 2 training rows, and `Fare` for 1 test row (`PassengerId = 1044`, a 3rd-class solo passenger from Southampton).

# %% [markdown]
# ### 3.3. Train vs. Test covariate shift: adversarial validation & effect sizes
# Earlier iterations compared train vs. test by:
# 1. Computing plug-in histogram **Jensen-Shannon divergence (JSD)** across Freedman-Diaconis bins (120 bins for `Fare` vs. 6 discrete bins after binning)—which conflates **bin count** with distribution shift because finite-sample JSD scales with $K / N$;
# 2. Running 15+ separate $\chi^2$ $p$-value tests on $N = 891$ (train) vs. $N = 418$ (test)—where losing half the sample size flips borderline $p$-values across $0.05$ even without genuine shift.
#
# Instead, we test covariate shift cleanly in two complementary ways:
# * **Adversarial validation:** train a cross-validated classifier to distinguish `train` from `test` rows (excluding `PassengerId`). ROC-AUC near `0.50` confirms the splits follow essentially the same feature distribution.
# * **Scale-invariant marginal & association checks:** two-sample Kolmogorov-Smirnov (KS) tests for numerical features, plus side-by-side **effect sizes** (ANOVA $\eta^2$ for categorical-vs-continuous pairs, Cramér's $V$ for categorical pairs) which do not shrink mechanically with $N$.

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
print("\nTwo-sample KS test (Train vs. Test marginal distributions):")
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
print(assoc_df)

# Compact visual check of Train vs. Test effect sizes, grouped and sorted by strength
eta_block = (
    assoc_df.filter(pl.col("Metric") == "ANOVA eta^2")
    .with_columns(pl.max_horizontal("Train", "Test").alias("_ord"))
    .sort("_ord", descending=True)
)
v_block = (
    assoc_df.filter(pl.col("Metric") == "Cramer's V")
    .with_columns(pl.max_horizontal("Train", "Test").alias("_ord"))
    .sort("_ord", descending=True)
)

fig, ax = plt.subplots(figsize=(10.5, 5.4), constrained_layout=True)

y_ticks: list[float] = []
y_labels: list[str] = []
tr_pts: list[float] = []
te_pts: list[float] = []
pt_ys: list[float] = []

section_specs = [
    ("ANOVA η²  (Categorical → Continuous)", eta_block, 0.0),
    ("Cramér's V  (Categorical ↔ Categorical)", v_block, len(eta_block) + 1.25),
]
for sec_title, block, y_start in section_specs:
    ax.text(
        0.0,
        y_start - 0.58,
        sec_title,
        ha="left",
        va="bottom",
        fontsize=8.3,
        fontweight="semibold",
        color=COLORS["muted"],
    )
    for offset, (pair_str, tr_v, te_v) in enumerate(
        block.select("Pair", "Train", "Test").iter_rows()
    ):
        y = y_start + offset
        clean_pair = pair_str.replace("<->", "↔").replace("->", "→")
        y_ticks.append(y)
        y_labels.append(clean_pair)
        pt_ys.append(y)
        tr_pts.append(float(tr_v))
        te_pts.append(float(te_v))

pt_y_arr = np.array(pt_ys)
tr_arr = np.array(tr_pts)
te_arr = np.array(te_pts)

# Subtle full-row guide rails and dumbbell connectors
ax.hlines(pt_y_arr, 0.0, 0.42, color=COLORS["grid"], linewidth=0.75, zorder=1)
ax.hlines(
    pt_y_arr,
    np.minimum(tr_arr, te_arr),
    np.maximum(tr_arr, te_arr),
    color=COLORS["spine"],
    linewidth=2.6,
    zorder=2,
)
ax.scatter(
    tr_arr,
    pt_y_arr,
    color=COLORS["train"],
    s=78,
    edgecolors=COLORS["canvas"],
    linewidths=1.3,
    zorder=4,
)
ax.scatter(
    te_arr,
    pt_y_arr,
    color=COLORS["test"],
    s=78,
    edgecolors=COLORS["canvas"],
    linewidths=1.3,
    zorder=4,
)

for y, tr_v, te_v in zip(pt_ys, tr_pts, te_pts, strict=True):
    gap = abs(tr_v - te_v)
    if gap >= 0.045:
        ax.text(
            max(tr_v, te_v) + 0.010,
            y,
            f"Δ {gap:.2f}",
            ha="left",
            va="center",
            fontsize=8.0,
            color=COLORS["muted"],
        )

ax.set_yticks(y_ticks)
ax.set_yticklabels(y_labels, color=COLORS["ink"])
ax.set_ylim(max(y_ticks) + 0.7, -1.05)
ax.set_xlim(-0.01, 0.435)
ax.set_xlabel("Effect size  (0 = independent, 1 = perfect association)")
style_ax(ax, grid_axis="x", hide_left=True, hide_bottom=True)

add_figure_header(
    fig,
    "Feature-Feature Associations Hold Steady Across Splits",
    (
        "Scale-invariant effect sizes in Train vs. Test · "
        "Strong Pclass → Fare link supports conditional imputation"
    ),
    legend_handles=[
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markersize=7.2,
            markerfacecolor=COLORS["train"],
            markeredgecolor=COLORS["canvas"],
            markeredgewidth=1.0,
            label=f"Train (n = {len(train_df):,})",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markersize=7.2,
            markerfacecolor=COLORS["test"],
            markeredgecolor=COLORS["canvas"],
            markeredgewidth=1.0,
            label=f"Test (n = {len(test_df):,})",
        ),
    ],
)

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
# Numerical correlation lower-triangle heatmaps (matched cell scale + single shared colorbar)
fig, (ax1, ax2, cax) = plt.subplots(
    1,
    3,
    figsize=(10.6, 4.7),
    gridspec_kw={"width_ratios": [1.0, 1.0, 0.045]},
    constrained_layout=True,
)

train_num_cols = ["Age", "Fare", "Parch", "SibSp", "Survived"]
test_num_cols = ["Age", "Fare", "Parch", "SibSp"]
corr_train = pairwise_corr(train_df, train_num_cols)
corr_test = pairwise_corr(test_df, test_num_cols)

corr_train_lower = corr_train.drop("feature").to_numpy()[1:, :-1]
mask_train = np.triu(np.ones_like(corr_train_lower, dtype=bool), k=1)

# Embed Test's 3x3 lower triangle into a matching 4x4 grid so cell sizes and row baselines align
corr_test_padded = np.full((4, 4), np.nan, dtype=float)
corr_test_padded[:3, :3] = corr_test.drop("feature").to_numpy()[1:, :-1]
mask_test_padded = np.ones((4, 4), dtype=bool)
mask_test_padded[:3, :3] = np.triu(np.ones((3, 3), dtype=bool), k=1)

heatmap_kws: dict[str, Any] = {
    "cmap": CORR_CMAP,
    "vmin": -0.5,
    "vmax": 0.5,
    "center": 0.0,
    "square": True,
    "linewidths": 3.0,
    "linecolor": COLORS["canvas"],
    "annot": True,
    "fmt": "+.2f",
    "annot_kws": {"size": 9.8, "weight": "semibold"},
}

sns.heatmap(
    corr_train_lower,
    ax=ax1,
    mask=mask_train,
    xticklabels=train_num_cols[:-1],
    yticklabels=train_num_cols[1:],
    cbar=False,
    **heatmap_kws,
)
ax1.set_title(f"Train Set  (n = {len(train_df):,})", loc="left", color=COLORS["slate"])
ax1.tick_params(axis="y", rotation=0)

sns.heatmap(
    corr_test_padded,
    ax=ax2,
    mask=mask_test_padded,
    xticklabels=[*test_num_cols[:-1], ""],
    yticklabels=[*test_num_cols[1:], ""],
    cbar=True,
    cbar_ax=cax,
    cbar_kws={"label": "Pearson r"},
    **heatmap_kws,
)
ax2.set_title(f"Test Set  (n = {len(test_df):,})", loc="left", color=COLORS["slate"])
ax2.tick_params(axis="y", rotation=0)
ax2.text(
    1.5,
    3.5,
    "Survived unlabeled in Test",
    ha="center",
    va="center",
    fontsize=8.4,
    style="italic",
    color=COLORS["muted"],
)

cax.set_yticks([-0.5, -0.25, 0.0, 0.25, 0.5])
cax.yaxis.label.set_color(COLORS["slate"])
cax.tick_params(colors=COLORS["slate"], labelsize=8.5, length=0)
for spine in cax.spines.values():
    spine.set_visible(False)

add_figure_header(
    fig,
    "Linear Correlations Across Raw Numerical Features",
    "Pairwise Pearson r (lower triangle) · Matched cell scales across Train and Test splits",
)

# %%
# Age distribution by survival + explicit age-band table
plot_survival_distributions(train_df, "Age")

age_bands = (
    train_df.filter(pl.col("Age").is_not_null())
    .with_columns(
        pl.when(pl.col("Age") <= 12)
        .then(pl.lit("01: Child (<=12)"))
        .when(pl.col("Age") <= 18)
        .then(pl.lit("02: Teen (13-18)"))
        .when(pl.col("Age") <= 26)
        .then(pl.lit("03: Young adult (19-26)"))
        .when(pl.col("Age") <= 40)
        .then(pl.lit("04: Adult (27-40)"))
        .otherwise(pl.lit("05: Older (41+)"))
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
age_bands

# %% [markdown]
# Notice how critical the age cutpoint is:
# * **Children (`Age <= 12`)** survived at **58.0%** overall—and **boys (`<= 12`) survived at 56.8% vs. 17.3% for adult males** (more than 3x higher).
# * **Young adults (`19-26`)** had the **lowest survival band (33.3%)**. Grouping the bottom two age quintiles (`Age <= ~26`, as in earlier versions) blends high-survival children with low-survival young adults and washes out the signal (`40.8%` for `<= 26` vs. `40.5%` for `> 26`). We therefore engineer an explicit `IsChild (Age <= 12)` indicator while retaining continuous imputed `Age` and an `AgeMissing` flag.

# %%
# Group-fare structure: Fare is shared across everyone on the same Ticket
manifest_tickets = (
    pl.concat([train_df.select("Ticket"), test_df.select("Ticket")])
    .group_by("Ticket")
    .len()
    .rename({"len": "TicketGroupSize"})
)
train_eda = train_df.join(manifest_tickets, on="Ticket", how="left").with_columns(
    (pl.col("Fare") / pl.col("TicketGroupSize")).alias("FarePerPerson"),
    (pl.col("Parch") + pl.col("SibSp") + 1).alias("Family_Size"),
    pl.col("Cabin").is_not_null().alias("HasCabin"),
    pl.col("Name")
    .str.split(",")
    .list.get(1)
    .str.split(".")
    .list.first()
    .str.strip_chars()
    .replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    .alias("RawTitle"),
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

print("Examples of shared tickets (each row lists the TOTAL group ticket price in Fare):")
print(
    pl.concat(
        [
            train_df.select(
                "PassengerId", "Pclass", "Name", "Ticket", "Fare", "SibSp", "Parch"
            ).with_columns(pl.lit("train").alias("Split")),
            test_df.select(
                "PassengerId", "Pclass", "Name", "Ticket", "Fare", "SibSp", "Parch"
            ).with_columns(pl.lit("test").alias("Split")),
        ]
    )
    .filter(pl.col("Ticket").is_in(["PC 17755", "19950"]))
    .sort("Ticket", "PassengerId")
)

# Compare raw Fare vs log1p(FarePerPerson) skewness
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2), constrained_layout=True)
raw_fare = train_eda["Fare"]
log_fpp = train_eda.select(pl.col("FarePerPerson").clip(lower_bound=0.0).log1p())["FarePerPerson"]

fare_panels = [
    (
        ax1,
        raw_fare,
        "Raw group ticket fare (£)",
        "Before · Raw group fare",
        COLORS["train"],
        True,
    ),
    (
        ax2,
        log_fpp,
        "Log per-person fare, log(1 + Fare / group size)",
        "After · Per-person log fare",
        COLORS["survived"],
        False,
    ),
]
for ax, vals, xlabel, title, color, is_gbp in fare_panels:
    sns.histplot(
        vals,
        bins=32,
        kde=True,
        stat="density",
        ax=ax,
        color=color,
        alpha=0.22,
        edgecolor=COLORS["canvas"],
        linewidth=0.6,
        line_kws={"linewidth": 2.1, "color": color},
    )
    med = float(np.median(vals.to_numpy()))
    skew_raw = vals.skew(bias=False)
    skew = float(skew_raw) if skew_raw is not None else 0.0
    ax.axvline(med, color=color, linestyle=(0, (4, 3)), linewidth=1.2, alpha=0.9)
    ymax = ax.get_ylim()[1]
    ax.set_ylim(0, ymax * 1.12)
    x_span = ax.get_xlim()[1] - ax.get_xlim()[0]
    med_label = (
        f"Median £{med:.2f}\nSkewness = {skew:.2f}"
        if is_gbp
        else f"Median {med:.2f}\nSkewness = {skew:.2f}"
    )
    ax.text(
        med + 0.025 * x_span,
        ax.get_ylim()[1] * 0.93,
        med_label,
        ha="left",
        va="top",
        fontsize=8.5,
        fontweight="medium",
        color=color,
    )
    if is_gbp:
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _pos: f"£{x:,.0f}"))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density" if is_gbp else "")
    ax.set_title(title, loc="left", color=COLORS["slate"])
    style_ax(ax, grid_axis="y", hide_left=True)

add_figure_header(
    fig,
    "Dividing by Ticket Group Size & Log-Scaling Removes Fare Skew",
    "Skewness drops from 4.79 to 0.07 while keeping high-fare shared-ticket passengers intact",
)

# %%
# Categorical & engineered-signal survival rates in a clean 2x3 overview grid
fig, axes = plt.subplots(2, 3, figsize=(12.4, 8.0), sharey=True, constrained_layout=True)

baseline = plot_survival_rate_ax(
    axes[0, 0], train_eda, "Sex", order=["male", "female"], labels=SEX_LABELS, title="Sex"
)
plot_survival_rate_ax(
    axes[0, 1],
    train_eda,
    "Pclass",
    order=[1, 2, 3],
    labels=PCLASS_LABELS,
    title="Passenger Class",
    show_ylabel=False,
)
plot_survival_rate_ax(
    axes[0, 2],
    train_eda,
    "Embarked",
    order=["S", "C", "Q"],
    labels=EMBARKED_LABELS,
    title="Port of Embarkation",
    show_ylabel=False,
)
plot_survival_rate_ax(
    axes[1, 0],
    train_eda,
    "HasCabin",
    order=[False, True],
    labels={False: "No Cabin", True: "Has Cabin"},
    title="Cabin Recorded",
)
plot_survival_rate_ax(
    axes[1, 1],
    train_eda,
    "Title",
    order=["Mr", "Rare", "Master", "Miss", "Mrs"],
    title="Passenger Title",
    show_ylabel=False,
)
plot_survival_rate_ax(
    axes[1, 2],
    train_eda.with_columns(
        pl.when(pl.col("Family_Size") == 1)
        .then(pl.lit("Solo (1)"))
        .when(pl.col("Family_Size") <= 4)
        .then(pl.lit("Small (2\u20134)"))
        .otherwise(pl.lit("Large (5+)"))
        .alias("FamilyGroup")
    ),
    "FamilyGroup",
    order=["Solo (1)", "Small (2\u20134)", "Large (5+)"],
    title="Family Size Bucket",
    show_ylabel=False,
)

add_figure_header(
    fig,
    "Survival Splits Sharply Along Sex, Class, Title, Cabin & Family Size",
    "Observed survival rates with capless 95% bootstrap CI whiskers across key domain features",
    legend_handles=[
        Patch(facecolor=COLORS["survived"], label="At or above avg"),
        Patch(facecolor=COLORS["perished"], label="Below avg"),
        Line2D(
            [0],
            [0],
            color=COLORS["muted"],
            linestyle=(0, (4, 3)),
            linewidth=1.1,
            label=f"Overall avg ({baseline:.1%})",
        ),
    ],
)

# %% [markdown]
# Every panel points directly to a concrete feature choice:
# * **`Sex` x `Pclass`** is the primary axis of separation.
# * **`HasCabin`** captures a massive survival split (**66.7%** vs. **30.0%**) in a single binary bit, without needing 8 sparse `Deck_*` indicators.
# * **`Title`** isolates boys (`Master`: **57.5%** vs. `Mr`: **15.7%**) and married vs. unmarried women even when `Age` is missing.
# * **`FamilyGroup`** captures the non-monotonic inverted-U: small families (2-4) survived at **57.9%**, whereas solo travelers (**30.4%**) and large families of 5+ (**16.1%**) fared much worse.

# %%
# 3-way interaction: Sex x Pclass x Age Group (normalized survival share + subgroup volume)
age_band_order = ["≤12", "13\u201326", "27\u201340", "41+", "Missing"]
train_grid = train_df.with_columns(
    pl.when(pl.col("Age").is_null())
    .then(pl.lit("Missing"))
    .when(pl.col("Age") <= 12)
    .then(pl.lit("≤12"))
    .when(pl.col("Age") <= 26)
    .then(pl.lit("13\u201326"))
    .when(pl.col("Age") <= 40)
    .then(pl.lit("27\u201340"))
    .otherwise(pl.lit("41+"))
    .alias("AgeGroup")
)
grid_counts = {
    (str(sex), int(pc), int(surv), str(band)): int(cnt)
    for sex, pc, surv, band, cnt in train_grid.group_by("Sex", "Pclass", "Survived", "AgeGroup")
    .len()
    .select("Sex", "Pclass", "Survived", "AgeGroup", "len")
    .iter_rows()
}

fig, axes = plt.subplots(
    2, 3, figsize=(12.2, 6.9), sharex=True, sharey=True, constrained_layout=True
)
engine_grid = fig.get_layout_engine()
if isinstance(engine_grid, ConstrainedLayoutEngine):
    engine_grid.set(h_pad=0.14)
x_idx = np.arange(len(age_band_order))
for r_idx, (sex_val, sex_name) in enumerate([("male", "Male"), ("female", "Female")]):
    for c_idx, (pc_val, pc_name) in enumerate(
        [(1, "1st Class"), (2, "2nd Class"), (3, "3rd Class")]
    ):
        ax = axes[r_idx, c_idx]
        perished = np.array(
            [grid_counts.get((sex_val, pc_val, 0, b), 0) for b in age_band_order], dtype=int
        )
        survived = np.array(
            [grid_counts.get((sex_val, pc_val, 1, b), 0) for b in age_band_order], dtype=int
        )
        totals = perished + survived
        rates = np.where(totals > 0, survived / np.maximum(totals, 1), 0.0)
        has_rows = totals > 0

        # Full-height 100% tracks for non-empty subgroups
        ax.bar(
            x_idx[has_rows],
            np.ones(int(has_rows.sum())),
            width=0.60,
            color=COLORS["track"],
            linewidth=0,
            zorder=1,
        )
        ax.bar(
            x_idx[has_rows],
            rates[has_rows],
            width=0.60,
            color=COLORS["survived"],
            linewidth=0,
            zorder=2,
        )
        ax.axhline(
            train_surv_rate,
            color=COLORS["muted"],
            linestyle=(0, (4, 3)),
            linewidth=0.9,
            alpha=0.75,
            zorder=3,
        )

        for xi, (tot, rate) in enumerate(zip(totals, rates, strict=True)):
            ax.text(
                xi,
                1.035,
                f"n={tot}" if tot > 0 else "n=0",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color=COLORS["muted"] if tot > 0 else COLORS["spine"],
            )
            if tot > 0:
                if rate >= 0.24:
                    ax.text(
                        xi,
                        rate - 0.06,
                        f"{rate:.0%}",
                        ha="center",
                        va="top",
                        fontsize=7.8,
                        fontweight="semibold",
                        color=COLORS["canvas"],
                        zorder=4,
                    )
                else:
                    ax.text(
                        xi,
                        rate + 0.035,
                        f"{rate:.0%}",
                        ha="center",
                        va="bottom",
                        fontsize=7.8,
                        fontweight="medium",
                        color=COLORS["slate"],
                        zorder=4,
                    )

        ax.set_xticks(x_idx)
        ax.set_xticklabels(age_band_order)
        ax.set_ylim(0, 1.16)
        ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.set_title(
            f"{sex_name} · {pc_name}  (n = {int(totals.sum()):,})",
            loc="left",
            fontsize=9.8,
            color=COLORS["slate"],
        )
        if r_idx == 1:
            ax.set_xlabel("Age group")
        if c_idx == 0:
            ax.set_ylabel("Survival rate")
        style_ax(ax, grid_axis="y", hide_left=True)

add_figure_header(
    fig,
    "Survival Rates Across Sex, Passenger Class, and Age Group",
    (
        "Normalized survival share per subgroup (subgroup headcount n above each track) · "
        "Every panel on a 0\u2013100% scale"
    ),
    legend_handles=[
        Patch(facecolor=COLORS["survived"], label=SURVIVAL_LABELS[1]),
        Patch(facecolor=COLORS["track"], label=SURVIVAL_LABELS[0]),
        Line2D(
            [0],
            [0],
            color=COLORS["muted"],
            linestyle=(0, (4, 3)),
            linewidth=1.0,
            label=f"Overall avg ({train_surv_rate:.1%})",
        ),
    ],
)

# %% [markdown]
# ## Step 4: Building a leakage-free preprocessing & feature pipeline <a id="step4"></a>
#
# ### 4.1. Why we keep all 891 passengers (no Isolation Forest pruning)
# Earlier versions dropped 1% of training rows (8 passengers) using `IsolationForest` on raw `Age`, `Fare`, `Parch`, `SibSp` before CV. Inspecting those 8 rows reveals why that is counterproductive:
# * Three are the `Fare = 512.33` 1st-class survivors on ticket `PC 17755` (Cardeza/Ward/Lesurer); Mrs. Cardeza (`PassengerId = 1235`) is in `test.csv` on the **exact same ticket**.
# * Four are the Fortune family on ticket `19950` (`Fare = 263.0`); two more Fortune relatives (`945`, `961`) are in `test.csv` on `19950`.
# * The remaining passenger is a member of a large 3rd-class family (`Goodwin`), mirroring the `Sage` family in `test.csv`.
#
# Dropping valid tail passengers removes test-like regimes from training and artificially inflates CV scores by removing hard/extreme rows from validation folds. Using `FarePerPerson = Fare / TicketGroupSize` resolves the group-fare distortion naturally while keeping all 891 training passengers.
#
# ### 4.2. Unsupervised passenger-manifest context (`TicketGroupSize`)
# Like `SibSp` and `Parch` (which already count relatives who happen to fall in `test.csv`), `TicketGroupSize` counts how many passengers on the ship manifest share a `Ticket` string. This uses **zero survival labels**, though we note explicitly that counting tickets across `train + test` is a transductive manifest attribute (available because the full passenger manifest is known prior to departure).

# %%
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


train_full, test_full = add_manifest_ticket_size(train_df, test_df)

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
# 3. **Readable `Title` categories:** rare titles (`count < 10` in the training fold) map to `"Rare"`; `OneHotEncoder(handle_unknown="ignore")` preserves readable column names (`Title_Master`, `Title_Miss`, ...) and eliminates the train/test `drop_first` reference mismatch bug while maintaining symmetric L2 regularization across categories.
# 4. **Fold-local MICE `Age` imputation + `AgeMissing` + `IsChild (Age <= 12)`:** `IterativeImputer` fits inside each fold on `Age`, `Pclass`, `Sex`, `LogFarePerPerson`, `Family_Size`, and `Title`, clipped to `[0.42, 80.0]`.
# 5. **Targeted numeric scaling:** `scale_numeric=True` standardizes **only continuous/ordinal columns** for linear, SVM, and KNN pipelines—preventing rare one-hot indicators from exploding Euclidean distances in KNN—while tree models run unscaled (`scale_numeric=False`).
# 6. **Optional fold-isolated Woman-Child-Group survival (`use_oof_group_survival`):** disabled throughout Step 5 (strictly inductive) and evaluated explicitly in Step 6 with leave-one-out calculation on training rows and fold-train-only lookup on validation/test rows.

# %%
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

    @staticmethod
    def _base_extract(df: pl.DataFrame) -> pl.DataFrame:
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

        if self.feature_set == "raw_clean":
            num_cols = ["Pclass", "Age_imp", "LogFare", "SibSp", "Parch"]
            bin_cols = ["Sex_num"]
            cat_cols = ["Embarked_clean"]
        elif self.feature_set == "plus_title_family":
            num_cols = ["Pclass", "Age_imp", "LogFare", "Family_Size"]
            bin_cols = ["Sex_num", "IsAlone"]
            cat_cols = ["Embarked_clean", "Title", "FamilyGroup"]
        elif self.feature_set == "plus_fare_ticket":
            num_cols = ["Pclass", "Age_imp", "LogFarePerPerson", "Family_Size", "TicketGroupSize"]
            bin_cols = ["Sex_num", "IsAlone"]
            cat_cols = ["Embarked_clean", "Title", "FamilyGroup"]
        elif self.feature_set == "engineered":
            num_cols = ["Pclass", "Age_imp", "LogFarePerPerson", "Family_Size", "TicketGroupSize"]
            bin_cols = ["Sex_num", "HasCabin", "AgeMissing", "IsChild", "IsAlone"]
            cat_cols = ["Embarked_clean", "Title", "FamilyGroup", "Pclass_Sex"]
        elif self.feature_set == "high_card_sparse":
            num_cols = ["Pclass", "Age_imp", "LogFarePerPerson", "Family_Size", "TicketGroupSize"]
            bin_cols = ["Sex_num", "HasCabin", "AgeMissing", "IsChild", "IsAlone"]
            cat_cols = ["Embarked_clean", "Title", "FamilyGroup", "Deck", "TicketPrefix"]
        else:
            raise ValueError(f"Unknown feature_set: {self.feature_set}")

        if self.use_oof_group_survival:
            num_cols = [*num_cols, "WCG_Survival"]

        return df.select(num_cols), df.select(bin_cols), df.select(cat_cols)

    def fit(self, X: pl.DataFrame, y: np.ndarray | pl.Series | None = None) -> TitanicPreprocessor:
        df = self._base_extract(X)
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
        cat_names = [str(name) for name in self.cat_ohe_.get_feature_names_out(self.cat_cols_)]

        self.scaler_: StandardScaler | None = (
            StandardScaler().fit(num_df.to_numpy().astype(float)) if self.scale_numeric else None
        )
        self.feature_names_out_ = np.array(
            [*self.num_cols_, *self.bin_cols_, *cat_names], dtype=object
        )
        return self

    def transform(self, X: pl.DataFrame) -> np.ndarray:
        df = self._base_extract(X)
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


# Sanity check: inspect engineered feature names and conditional imputations
X_raw = train_full.drop("Survived")
y_raw = train_full["Survived"].to_numpy()
X_test_raw = test_full
ticket_groups = train_full["Ticket"].to_numpy()

sample_prep = TitanicPreprocessor(feature_set="engineered", scale_numeric=False).fit(X_raw, y_raw)
X_transformed = sample_prep.transform(X_raw)
X_test_transformed = sample_prep.transform(X_test_raw)
feature_names = [str(f) for f in sample_prep.get_feature_names_out()]

p3_s_fare = sample_prep.fare_medians_pe_[(3, "S")]
print(f"Engineered matrix shapes: train={X_transformed.shape}, test={X_test_transformed.shape}")
print(f"Conditional Fare median for (Pclass=3, Embarked=S): {p3_s_fare:.2f}")
print(f"Features ({len(feature_names)}): {feature_names}")

# %% [markdown]
# ## Step 5: Modeling, ablation, nested CV & diagnostics (Strictly Inductive) <a id="step5"></a>
#
# ### 5.1. Baseline models across 4 diverse families
# To avoid an ensemble of near-identical trees, we evaluate **7 models across 4 distinct families**:
# * **Linear:** `LogisticRegression` (L2 regularized, numeric scaling)
# * **Kernel:** `CalibratedClassifierCV(SVC(kernel="rbf"), cv=5, ensemble=False)` (numeric scaling; uses modern scikit-learn calibration rather than deprecated `SVC(probability=True)`)
# * **Distance:** `KNeighborsClassifier` (scaling only continuous features so binary indicators don't explode distances)
# * **Tree ensembles (unscaled):** `RandomForestClassifier`, `XGBClassifier`, `LGBMClassifier`, `CatBoostClassifier`
#
# Every model is evaluated under two CV schemes:
# 1. **`RepeatedStratifiedKFold(5x10 = 50 folds)`:** every passenger is validated equally 10 times; mirrors the ~36% ticket overlap of `test.csv`.
# 2. **`StratifiedGroupKFold(5 folds, groups=Ticket)`:** zero ticket overlap between train and validation folds; measures strict generalization to unseen families.

# %%
def build_baseline_pipelines(
    *,
    feature_set: str = "engineered",
    use_wcg: bool = False,
) -> list[tuple[str, Pipeline]]:
    """Build 7 leakage-free pipelines spanning linear, kernel, distance, and tree families."""
    specs: list[tuple[str, Any, bool]] = [
        ("LogisticRegression", LogisticRegression(max_iter=1000, C=1.0), True),
        (
            "CalibratedSVC",
            CalibratedClassifierCV(SVC(C=1.0, kernel="rbf"), cv=5, ensemble=False),
            True,
        ),
        ("KNeighbors", KNeighborsClassifier(n_neighbors=9), True),
        (
            "RandomForest",
            RandomForestClassifier(
                n_estimators=200, max_depth=8, min_samples_leaf=2, random_state=0, n_jobs=1
            ),
            False,
        ),
        (
            "XGBoost",
            XGBClassifier(
                n_estimators=150,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=0,
                eval_metric="logloss",
                n_jobs=1,
            ),
            False,
        ),
        (
            "LightGBM",
            lgb.LGBMClassifier(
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
            False,
        ),
        (
            "CatBoost",
            CatBoostClassifier(
                iterations=200,
                depth=5,
                learning_rate=0.05,
                logging_level="Silent",
                random_seed=0,
                allow_writing_files=False,
                thread_count=1,
            ),
            False,
        ),
    ]
    return [
        (
            name,
            Pipeline(
                [
                    (
                        "prep",
                        TitanicPreprocessor(
                            feature_set=feature_set,
                            scale_numeric=scale_num,
                            use_oof_group_survival=use_wcg,
                        ),
                    ),
                    ("clf", est),
                ]
            ),
        )
        for name, est, scale_num in specs
    ]


rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=0)
sgkf = StratifiedGroupKFold(n_splits=5)

baseline_rows = []
for name, pipe in build_baseline_pipelines(feature_set="engineered", use_wcg=False):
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
            "Model": name,
            "Train Acc": float(rskf_res["train_accuracy"].mean()),
            "RSKF Acc": float(rskf_res["test_accuracy"].mean()),
            "RSKF SD": float(rskf_res["test_accuracy"].std()),
            "RSKF AUC": float(rskf_res["test_roc_auc"].mean()),
            "RSKF Brier": float(-rskf_res["test_neg_brier_score"].mean()),
            "SGKF Acc": float(sgkf_res["test_accuracy"].mean()),
            "Fit (s)": float(rskf_res["fit_time"].mean()),
        }
    )

baseline_df = pl.DataFrame(baseline_rows).sort("RSKF Acc", descending=True)
baseline_df

# %%
# Side-by-side comparison of RSKF (5x10) vs. SGKF (Ticket-grouped) as a dot-and-interval chart
fig, ax = plt.subplots(figsize=(10.8, 5.1), constrained_layout=True)
names = baseline_df["Model"].to_list()
rskf_acc = baseline_df["RSKF Acc"].to_numpy()
rskf_sd = baseline_df["RSKF SD"].to_numpy()
sgkf_acc = baseline_df["SGKF Acc"].to_numpy()

y_pos = np.arange(len(names), dtype=float)
display_names = [f"{MODEL_LABELS.get(n, n)}  ({MODEL_FAMILIES.get(n, '')})" for n in names]

x_data_min, x_data_max = 0.785, 0.868
col_rskf_x = 0.880
col_sgkf_x = 0.898

# Subtle horizontal guide rails and translucent ±1 SD interval pills
ax.hlines(y_pos, x_data_min, x_data_max, color=COLORS["grid"], linewidth=0.85, zorder=1)
ax.hlines(
    y_pos,
    rskf_acc - rskf_sd,
    rskf_acc + rskf_sd,
    color=COLORS["train"],
    linewidth=6.0,
    alpha=0.18,
    capstyle="round",
    zorder=2,
)
ax.hlines(
    y_pos,
    np.minimum(rskf_acc, sgkf_acc),
    np.maximum(rskf_acc, sgkf_acc),
    color=COLORS["spine"],
    linewidth=1.8,
    zorder=3,
)

ax.scatter(
    rskf_acc,
    y_pos,
    color=COLORS["train"],
    s=82,
    edgecolors=COLORS["canvas"],
    linewidths=1.3,
    zorder=5,
)
ax.scatter(
    sgkf_acc,
    y_pos,
    marker="D",
    color=COLORS["survived"],
    s=56,
    edgecolors=COLORS["canvas"],
    linewidths=1.2,
    zorder=5,
)

# Clean right-hand score table separated by a hairline
ax.axvline(x_data_max + 0.002, color=COLORS["grid"], linewidth=0.9, zorder=1)
ax.text(
    col_rskf_x,
    -0.68,
    "RSKF",
    ha="center",
    va="bottom",
    fontsize=8.2,
    fontweight="semibold",
    color=COLORS["train"],
)
ax.text(
    col_sgkf_x,
    -0.68,
    "SGKF",
    ha="center",
    va="bottom",
    fontsize=8.2,
    fontweight="semibold",
    color=COLORS["survived"],
)

for idx, (r_val, g_val) in enumerate(zip(rskf_acc, sgkf_acc, strict=True)):
    ax.text(
        col_rskf_x,
        idx,
        f"{r_val:.1%}",
        ha="center",
        va="center",
        fontsize=8.7,
        fontweight="semibold",
        color=COLORS["ink"],
    )
    ax.text(
        col_sgkf_x,
        idx,
        f"{g_val:.1%}",
        ha="center",
        va="center",
        fontsize=8.6,
        color=COLORS["slate"],
    )

ax.set_yticks(y_pos)
ax.set_yticklabels(display_names, color=COLORS["ink"])
ax.set_ylim(len(names) - 0.35, -1.05)
ax.set_xlim(x_data_min, 0.908)
ax.set_xticks([0.79, 0.81, 0.83, 0.85, 0.87])
ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
ax.set_xlabel(
    "Cross-validation accuracy",
    x=(0.5 * (x_data_min + x_data_max) - x_data_min) / (0.908 - x_data_min),
)
style_ax(ax, grid_axis="x", hide_left=True, hide_bottom=True)

add_figure_header(
    fig,
    "Linear & Kernel Models Match Gradient Boosted Trees",
    (
        "Inductive CV accuracy across 4 model families · "
        "Shaded pills show ±1 SD across 5\u00d710 RSKF folds"
    ),
    legend_handles=[
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markersize=7.2,
            markerfacecolor=COLORS["train"],
            markeredgecolor=COLORS["canvas"],
            markeredgewidth=1.0,
            label="RepeatedStratifiedKFold (5\u00d710, ±1 SD)",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            linestyle="None",
            markersize=6.2,
            markerfacecolor=COLORS["survived"],
            markeredgecolor=COLORS["canvas"],
            markeredgewidth=1.0,
            label="StratifiedGroupKFold (Ticket-grouped)",
        ),
    ],
)

# %% [markdown]
# Adding `LogisticRegression` and `CalibratedSVC` pays off immediately: regularized linear and kernel models now compete head-to-head with gradient boosted trees (~83% accuracy on both `RSKF` and `SGKF`), providing genuine architectural diversity for ensembling.
#
# ### 5.2. Systematic feature ablation study
# Instead of bundling multiple feature removals into an unverified leap, let's quantify each feature block on the exact same 5x10 `RepeatedStratifiedKFold` across 5 representative models (`LogisticRegression`, `CalibratedSVC`, `KNeighbors`, `RandomForest`, `XGBoost`):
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
ablation_models = ["LogisticRegression", "CalibratedSVC", "KNeighbors", "RandomForest", "XGBoost"]

ablation_rows = []
for label, fset in ablation_sets:
    pipes = dict(build_baseline_pipelines(feature_set=fset, use_wcg=False))
    row: dict[str, Any] = {"Feature Set": label}
    accs = []
    for m_name in ablation_models:
        res = cross_validate(pipes[m_name], X_raw, y_raw, cv=rskf, scoring="accuracy", n_jobs=-1)
        acc = float(res["test_score"].mean())
        row[m_name] = round(acc, 4)
        accs.append(acc)
    row["Mean Acc"] = round(float(np.mean(accs)), 4)
    ablation_rows.append(row)

ablation_df = pl.DataFrame(ablation_rows)
ablation_df

# %%
# Visualize ablation progression with direct end-of-line labels and horizontal step names
fig, ax = plt.subplots(figsize=(10.8, 4.9), constrained_layout=True)
x_steps = np.arange(len(ablation_sets), dtype=float)
step_tick_labels = [
    "1. Raw\nclean",
    "2. + Title &\nFamily",
    "3. + Per-Person\nFare & Ticket",
    "4. Engineered\n(compact)",
    "5. + Sparse Deck\n& TicketPrefix",
]
palette = {
    "LogisticRegression": COLORS["train"],
    "CalibratedSVC": COLORS["accent"],
    "KNeighbors": COLORS["test"],
    "RandomForest": COLORS["survived"],
    "XGBoost": COLORS["ink"],
}

# Subtle vertical band spotlighting the selected compact feature set (Step 4)
ax.axvspan(2.68, 3.32, color=COLORS["survived_soft"], alpha=0.35, zorder=0)

end_points: list[tuple[float, str, str]] = []
for m_name in ablation_models:
    vals = ablation_df[m_name].to_numpy()
    ax.plot(
        x_steps,
        vals,
        marker="o",
        linewidth=2.1,
        markersize=6.4,
        markeredgecolor=COLORS["canvas"],
        markeredgewidth=1.2,
        color=palette[m_name],
        zorder=4,
    )
    end_points.append((float(vals[-1]), m_name, palette[m_name]))

# De-overlap direct right-end labels cleanly
end_points.sort(key=lambda item: item[0])
min_sep = 0.0026
adjusted_ys = [pt[0] for pt in end_points]
for i in range(1, len(adjusted_ys)):
    if adjusted_ys[i] - adjusted_ys[i - 1] < min_sep:
        adjusted_ys[i] = adjusted_ys[i - 1] + min_sep

for (y_end, m_name, color), y_adj in zip(end_points, adjusted_ys, strict=True):
    if abs(y_adj - y_end) > 0.0005:
        ax.plot(
            [4.06, 4.16],
            [y_end, y_adj],
            color=COLORS["spine"],
            linewidth=0.8,
            zorder=2,
        )
    ax.text(
        4.19,
        y_adj,
        f"{MODEL_LABELS.get(m_name, m_name)}  ({y_end:.1%})",
        ha="left",
        va="center",
        fontsize=8.5,
        fontweight="semibold" if m_name == "XGBoost" else "medium",
        color=color,
    )

ymin, ymax = ax.get_ylim()
y_top = max(ymax, max(adjusted_ys)) + 0.0052
ax.set_ylim(ymin - 0.002, y_top)
ax.text(
    3.0,
    y_top - 0.0008,
    "Selected",
    ha="center",
    va="top",
    fontsize=8.2,
    fontweight="semibold",
    color=COLORS["survived"],
)

ax.set_xlim(-0.22, 5.45)
ax.set_xticks(x_steps)
ax.set_xticklabels(step_tick_labels)
ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
ax.set_ylabel("Mean 5\u00d710 RSKF accuracy")
style_ax(ax, grid_axis="y", hide_left=True)

add_figure_header(
    fig,
    "Compact Domain Features Lift Every Model Family",
    (
        "Leakage-free 5\u00d710 RSKF accuracy across ablation blocks · "
        "Sparse Deck/TicketPrefix dummies hurt generalization"
    ),
)

# %% [markdown]
# The ablation confirms our design quantitatively:
# * Adding `Title` + `FamilyGroup` lifts every model immediately (most dramatically `LogisticRegression`, +2.2 pp).
# * Adding `FarePerPerson` + `TicketGroupSize` and `HasCabin` + `IsChild` + `Pclass_Sex` pushes `engineered` to the top mean accuracy across all 5 families.
# * Adding sparse `Deck_*` + `TicketPrefix_*` drops mean accuracy—especially for `LogisticRegression` and `KNeighbors`—confirming that compact domain indicators (`HasCabin`, `TicketGroupSize`) strictly dominate high-cardinality one-hot expansions on $N = 891$.
#
# ### 5.3. Nested cross-validation, hyperparameter tuning & ensembling
# To obtain an **unbiased** estimate of tuned-model and ensemble performance, we run **true nested 5x5 cross-validation**:
# * Inside each outer training fold, `GridSearchCV` (inner 5-fold CV, `scoring="accuracy"`, `n_jobs=-1`) tunes each of the 7 pipelines over small-data regularization grids.
# * Tuned base pipelines, **Hard Voting**, **Soft Voting**, and **Stacking** (`StackingClassifier` with L2 `LogisticRegression` meta-learner) are evaluated strictly on the held-out outer fold.

# %%
def build_tuning_specs(*, use_wcg: bool = False) -> list[tuple[str, Pipeline, dict[str, Any]]]:
    """Return (name, pipeline, param_grid) tuples with small-data regularization grids."""
    return [
        (
            "lr",
            Pipeline(
                [
                    (
                        "prep",
                        TitanicPreprocessor(scale_numeric=True, use_oof_group_survival=use_wcg),
                    ),
                    ("clf", LogisticRegression(max_iter=1000)),
                ]
            ),
            {"clf__C": [0.1, 0.5, 1.0, 3.0]},
        ),
        (
            "svc",
            Pipeline(
                [
                    (
                        "prep",
                        TitanicPreprocessor(scale_numeric=True, use_oof_group_survival=use_wcg),
                    ),
                    ("clf", CalibratedClassifierCV(SVC(kernel="rbf"), cv=5, ensemble=False)),
                ]
            ),
            {"clf__estimator__C": [0.5, 1.0, 3.0], "clf__estimator__gamma": ["scale", 0.05]},
        ),
        (
            "knn",
            Pipeline(
                [
                    (
                        "prep",
                        TitanicPreprocessor(scale_numeric=True, use_oof_group_survival=use_wcg),
                    ),
                    ("clf", KNeighborsClassifier()),
                ]
            ),
            {"clf__n_neighbors": [7, 11, 15], "clf__weights": ["uniform", "distance"]},
        ),
        (
            "rf",
            Pipeline(
                [
                    (
                        "prep",
                        TitanicPreprocessor(scale_numeric=False, use_oof_group_survival=use_wcg),
                    ),
                    ("clf", RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=1)),
                ]
            ),
            {"clf__max_depth": [6, 8, None], "clf__min_samples_leaf": [1, 2, 4]},
        ),
        (
            "xgb",
            Pipeline(
                [
                    (
                        "prep",
                        TitanicPreprocessor(scale_numeric=False, use_oof_group_survival=use_wcg),
                    ),
                    (
                        "clf",
                        XGBClassifier(
                            n_estimators=150,
                            subsample=0.8,
                            colsample_bytree=0.8,
                            random_state=0,
                            eval_metric="logloss",
                            n_jobs=1,
                        ),
                    ),
                ]
            ),
            {
                "clf__max_depth": [3, 5],
                "clf__learning_rate": [0.03, 0.05],
                "clf__min_child_weight": [2, 5],
            },
        ),
        (
            "lgb",
            Pipeline(
                [
                    (
                        "prep",
                        TitanicPreprocessor(scale_numeric=False, use_oof_group_survival=use_wcg),
                    ),
                    (
                        "clf",
                        lgb.LGBMClassifier(
                            n_estimators=150,
                            subsample=0.8,
                            colsample_bytree=0.8,
                            verbosity=-1,
                            random_state=0,
                            n_jobs=1,
                        ),
                    ),
                ]
            ),
            {
                "clf__num_leaves": [7, 15],
                "clf__learning_rate": [0.03, 0.05],
                "clf__min_child_samples": [15, 25],
            },
        ),
        (
            "cat",
            Pipeline(
                [
                    (
                        "prep",
                        TitanicPreprocessor(scale_numeric=False, use_oof_group_survival=use_wcg),
                    ),
                    (
                        "clf",
                        CatBoostClassifier(
                            iterations=200,
                            logging_level="Silent",
                            random_seed=0,
                            allow_writing_files=False,
                            thread_count=1,
                        ),
                    ),
                ]
            ),
            {
                "clf__depth": [4, 6],
                "clf__learning_rate": [0.03, 0.05],
                "clf__l2_leaf_reg": [3, 7],
            },
        ),
    ]


def run_nested_cv_evaluation(
    X: pl.DataFrame,
    y: np.ndarray,
    *,
    use_wcg: bool = False,
) -> tuple[
    pl.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray], list[tuple[np.ndarray, Any]]
]:
    """Run unbiased 5x5 nested CV for all 7 models plus Hard Vote, Soft Vote, and Stacking."""
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    base_names = [name for name, _, _ in build_tuning_specs(use_wcg=use_wcg)]
    all_names = [*base_names, "hard_vote", "soft_vote", "stacking"]

    oof_probs: dict[str, np.ndarray] = {n: np.zeros(len(y), dtype=float) for n in all_names}
    oof_preds: dict[str, np.ndarray] = {n: np.zeros(len(y), dtype=int) for n in all_names}
    fold_soft_models: list[tuple[np.ndarray, Any]] = []

    t0 = time.perf_counter()
    for tr_idx, va_idx in outer_cv.split(X, y):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va = X[va_idx]
        tuned_estimators: list[tuple[str, Any]] = []

        for name, pipe, grid in build_tuning_specs(use_wcg=use_wcg):
            gs = GridSearchCV(pipe, grid, cv=inner_cv, scoring="accuracy", n_jobs=-1)
            gs.fit(X_tr, y_tr)
            best_est = gs.best_estimator_
            tuned_estimators.append((name, best_est))
            prob = np.asarray(best_est.predict_proba(X_va))[:, 1]
            oof_probs[name][va_idx] = prob
            oof_preds[name][va_idx] = (prob >= 0.5).astype(int)

        # Ensembles fitted strictly on the outer training fold
        soft_vote = VotingClassifier(estimators=tuned_estimators, voting="soft")
        soft_vote.fit(X_tr, y_tr)
        soft_p = np.asarray(soft_vote.predict_proba(X_va))[:, 1]
        oof_probs["soft_vote"][va_idx] = soft_p
        oof_preds["soft_vote"][va_idx] = (soft_p >= 0.5).astype(int)
        fold_soft_models.append((va_idx, soft_vote))

        hard_p = (np.mean([oof_preds[n][va_idx] for n in base_names], axis=0) >= 0.5).astype(int)
        oof_preds["hard_vote"][va_idx] = hard_p

        stack = StackingClassifier(
            estimators=tuned_estimators,
            final_estimator=LogisticRegression(C=0.5, max_iter=1000),
            cv=inner_cv,
            n_jobs=-1,
        )
        stack.fit(X_tr, y_tr)
        stack_p = np.asarray(stack.predict_proba(X_va))[:, 1]
        oof_probs["stacking"][va_idx] = stack_p
        oof_preds["stacking"][va_idx] = (stack_p >= 0.5).astype(int)

    elapsed = time.perf_counter() - t0
    print(f"Nested 5x5 CV completed in {elapsed:.1f}s (use_wcg={use_wcg}).")

    rows = []
    for name in all_names:
        acc = float(accuracy_score(y, oof_preds[name]))
        auc = None if name == "hard_vote" else float(roc_auc_score(y, oof_probs[name]))
        brier = None if name == "hard_vote" else float(brier_score_loss(y, oof_probs[name]))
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


inductive_summary, ind_oof_probs, ind_oof_preds, ind_fold_models = run_nested_cv_evaluation(
    X_raw, y_raw, use_wcg=False
)
inductive_summary

# %% [markdown]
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

perm_feature_labels = {
    "Sex": "Sex",
    "Name": "Name (Title)",
    "Pclass": "Passenger Class",
    "Age": "Age",
    "SibSp": "Siblings / Spouses",
    "Parch": "Parents / Children",
    "TicketGroupSize": "Ticket Group Size",
    "Embarked": "Port of Embarkation",
    "Fare": "Fare",
    "Cabin": "Cabin (HasCabin)",
}

fig, ax = plt.subplots(figsize=(10.6, 4.9), constrained_layout=True)
y_pos = np.arange(len(perm_df), dtype=float)
raw_names = perm_df["Raw Column"].to_list()
drops = perm_df["Mean Acc Drop"].to_numpy()
sds = perm_df["SD Across Folds"].to_numpy()
is_driver = drops > 0.005
row_colors = [COLORS["train"] if flag else COLORS["perished"] for flag in is_driver]

x_min = min(-0.015, float(np.min(drops - sds)) - 0.005)
x_max = float(np.max(drops + sds)) + 0.022

ax.hlines(y_pos, x_min, x_max, color=COLORS["grid"], linewidth=0.75, zorder=1)
ax.axvline(0.0, color=COLORS["slate"], linewidth=0.9, alpha=0.7, zorder=2)

for idx, (drop, sd, color, driver) in enumerate(
    zip(drops, sds, row_colors, is_driver, strict=True)
):
    ax.hlines(
        idx,
        drop - sd,
        drop + sd,
        color=color,
        linewidth=5.8,
        alpha=0.18 if driver else 0.25,
        capstyle="round",
        zorder=2,
    )
    ax.hlines(idx, 0.0, drop, color=color, linewidth=2.2, zorder=3)
    ax.scatter(
        drop,
        idx,
        color=color,
        s=78,
        edgecolors=COLORS["canvas"],
        linewidths=1.3,
        zorder=5,
    )
    label_x = max(drop + sd, 0.0) + 0.0035
    ax.text(
        label_x,
        idx,
        f"{drop:+.1%}",
        ha="left",
        va="center",
        fontsize=8.5,
        fontweight="semibold" if driver else "normal",
        color=COLORS["ink"] if driver else COLORS["muted"],
    )

ax.set_yticks(y_pos)
ax.set_yticklabels([perm_feature_labels.get(c, c) for c in raw_names], color=COLORS["ink"])
ax.invert_yaxis()
ax.set_xlim(x_min, x_max)
ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
ax.set_xlabel("Mean out-of-fold accuracy drop when permuted")
style_ax(ax, grid_axis="x", hide_left=True, hide_bottom=True)

add_figure_header(
    fig,
    "Sex, Title, Class, Age & Family Drive Ensemble Accuracy",
    (
        "Out-of-fold permutation importance for the inductive Soft Voting ensemble · "
        "Shaded pills = ±1 SD across 5 outer folds"
    ),
    legend_handles=[
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markersize=7.0,
            markerfacecolor=COLORS["train"],
            markeredgecolor=COLORS["canvas"],
            markeredgewidth=1.0,
            label="Primary driver (> 0.5 pp drop)",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markersize=7.0,
            markerfacecolor=COLORS["perished"],
            markeredgecolor=COLORS["canvas"],
            markeredgewidth=1.0,
            label="Marginal / redundant input",
        ),
    ],
)

# %%
# 3-panel OOF diagnostic figure: Confusion Matrix, Calibration Curve, Threshold Sensitivity
soft_prob = ind_oof_probs["soft_vote"]
soft_pred = ind_oof_preds["soft_vote"]
cm = confusion_matrix(y_raw, soft_pred)
cm_norm = cm / cm.sum(axis=1, keepdims=True)
prob_true, prob_pred = calibration_curve(y_raw, soft_prob, n_bins=8, strategy="quantile")
brier_val = float(brier_score_loss(y_raw, soft_prob))

thresholds = np.linspace(0.30, 0.70, 81)
thresh_accs = np.array([accuracy_score(y_raw, (soft_prob >= t).astype(int)) for t in thresholds])
best_t_idx = int(np.argmax(thresh_accs))
best_t = float(thresholds[best_t_idx])
acc_at_half = float(accuracy_score(y_raw, soft_pred))

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.9), constrained_layout=True)

# Panel 1: Theme-matched Confusion Matrix
annot_labels = np.array(
    [[f"{cm[i, j]}\n({cm_norm[i, j]:.1%})" for j in range(2)] for i in range(2)]
)
sns.heatmap(
    cm_norm,
    ax=ax1,
    annot=annot_labels,
    fmt="",
    cmap=CONFUSION_CMAP,
    vmin=0.0,
    vmax=1.0,
    cbar=False,
    square=True,
    linewidths=3.5,
    linecolor=COLORS["canvas"],
    annot_kws={"size": 10.2, "weight": "semibold"},
)
ax1.set_xticklabels(["Predicted\nPerished", "Predicted\nSurvived"])
ax1.set_yticklabels(["Actual\nPerished", "Actual\nSurvived"], rotation=0)
ax1.set_title(f"Confusion Matrix · Acc = {acc_at_half:.1%}", loc="left", color=COLORS["slate"])

# Panel 2: Reliability / Calibration Curve + Prediction Density Strip
diag = np.linspace(0.0, 1.0, 50)
ax2.fill_between(
    diag,
    np.clip(diag - 0.05, 0.0, 1.0),
    np.clip(diag + 0.05, 0.0, 1.0),
    color=COLORS["track"],
    alpha=0.9,
    zorder=0,
)
ax2.plot(
    [0, 1],
    [0, 1],
    linestyle=(0, (4, 3)),
    color=COLORS["muted"],
    linewidth=1.0,
    zorder=1,
)
hist_counts, hist_edges = np.histogram(soft_prob, bins=16, range=(0.0, 1.0))
hist_heights = 0.14 * (hist_counts / max(int(hist_counts.max()), 1))
ax2.bar(
    hist_edges[:-1],
    hist_heights,
    width=np.diff(hist_edges) * 0.86,
    align="edge",
    color=COLORS["train"],
    alpha=0.18,
    linewidth=0,
    zorder=2,
)
ax2.plot(
    prob_pred,
    prob_true,
    marker="o",
    linewidth=2.1,
    markersize=6.6,
    markeredgecolor=COLORS["canvas"],
    markeredgewidth=1.2,
    color=COLORS["train"],
    zorder=4,
)
ax2.text(
    0.04,
    0.94,
    f"Soft Vote\nBrier = {brier_val:.3f}",
    ha="left",
    va="top",
    fontsize=8.6,
    fontweight="semibold",
    color=COLORS["train"],
)
ax2.text(
    0.96,
    0.17,
    "Prediction density",
    ha="right",
    va="bottom",
    fontsize=7.6,
    color=COLORS["muted"],
)
ax2.set_xlim(0, 1)
ax2.set_ylim(0, 1)
ax2.set_box_aspect(1)
ax2.set_xlabel("Mean predicted survival prob.")
ax2.set_ylabel("Observed survival fraction")
ax2.set_title("Probability Calibration", loc="left", color=COLORS["slate"])
style_ax(ax2, grid_axis="both")

# Panel 3: Threshold Sensitivity with direct callouts
y_floor = float(np.min(thresh_accs)) - 0.004
y_ceil = float(np.max(thresh_accs)) + 0.0065
ax3.fill_between(thresholds, y_floor, thresh_accs, color=COLORS["survived"], alpha=0.09, zorder=1)
ax3.plot(thresholds, thresh_accs, color=COLORS["survived"], linewidth=2.1, zorder=3)
ax3.axvline(0.5, color=COLORS["muted"], linestyle=(0, (4, 3)), linewidth=1.0, zorder=2)
ax3.scatter(
    [0.5],
    [acc_at_half],
    color=COLORS["train"],
    s=58,
    edgecolors=COLORS["canvas"],
    linewidths=1.2,
    zorder=5,
)
ax3.scatter(
    [best_t],
    [thresh_accs[best_t_idx]],
    color=COLORS["test"],
    s=58,
    edgecolors=COLORS["canvas"],
    linewidths=1.2,
    zorder=5,
)
ax3.text(
    0.488,
    y_floor + 0.0022,
    f"Default t = 0.50\n{acc_at_half:.1%} acc",
    ha="right",
    va="bottom",
    fontsize=8.2,
    fontweight="semibold",
    color=COLORS["train"],
)
ax3.annotate(
    f"Noisy edge peak\nt = {best_t:.2f} ({thresh_accs[best_t_idx]:.1%})",
    xy=(best_t, float(thresh_accs[best_t_idx])),
    xytext=(0.652, y_ceil - 0.0014),
    ha="right",
    va="top",
    fontsize=8.1,
    fontweight="medium",
    color=COLORS["test"],
    arrowprops={"arrowstyle": "-", "color": COLORS["test"], "linewidth": 0.9, "alpha": 0.8},
)
ax3.set_ylim(y_floor, y_ceil)
ax3.set_xlim(0.29, 0.71)
ax3.set_box_aspect(1)
ax3.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
ax3.set_xlabel("Decision threshold")
ax3.set_ylabel("OOF accuracy")
ax3.set_title("Threshold Sensitivity", loc="left", color=COLORS["slate"])
style_ax(ax3, grid_axis="both")

add_figure_header(
    fig,
    "Out-of-Fold Diagnostics: Inductive Soft Voting Ensemble",
    (
        f"Well-calibrated probabilities (Brier = {brier_val:.3f}) · "
        f"Noisy edge peak at t = {best_t:.2f} argues for keeping t = 0.50"
    ),
)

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
# To be fully transparent about the **inductive vs. shared-ticket trade-off**, we evaluate **Inductive (`engineered`)** vs. **Group-Aware (`engineered + OOF WCG`)** side-by-side on **both** `RepeatedStratifiedKFold` (matching Titanic's shared-ticket test split) and `StratifiedGroupKFold` (strict unseen-ticket generalization).

# %%
compare_rows = []
for name in [
    "LogisticRegression",
    "CalibratedSVC",
    "KNeighbors",
    "RandomForest",
    "XGBoost",
    "LightGBM",
    "CatBoost",
]:
    ind_pipe = dict(build_baseline_pipelines(feature_set="engineered", use_wcg=False))[name]
    wcg_pipe = dict(build_baseline_pipelines(feature_set="engineered", use_wcg=True))[name]

    ind_rskf = float(
        cross_validate(ind_pipe, X_raw, y_raw, cv=rskf, scoring="accuracy", n_jobs=-1)[
            "test_score"
        ].mean()
    )
    wcg_rskf = float(
        cross_validate(wcg_pipe, X_raw, y_raw, cv=rskf, scoring="accuracy", n_jobs=-1)[
            "test_score"
        ].mean()
    )
    ind_sgkf = float(
        cross_validate(
            ind_pipe, X_raw, y_raw, cv=sgkf, groups=ticket_groups, scoring="accuracy", n_jobs=-1
        )["test_score"].mean()
    )
    wcg_sgkf = float(
        cross_validate(
            wcg_pipe, X_raw, y_raw, cv=sgkf, groups=ticket_groups, scoring="accuracy", n_jobs=-1
        )["test_score"].mean()
    )
    compare_rows.append(
        {
            "Model": name,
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
ensemble_comparison = pl.DataFrame(
    {
        "Ensemble": ["Hard Voting", "Soft Voting", "Stacking"],
        "Inductive Nested Acc": [
            round(float(accuracy_score(y_raw, ind_oof_preds[k])), 4)
            for k in ("hard_vote", "soft_vote", "stacking")
        ],
        "Inductive Brier": [
            None,
            round(float(brier_score_loss(y_raw, ind_oof_probs["soft_vote"])), 4),
            round(float(brier_score_loss(y_raw, ind_oof_probs["stacking"])), 4),
        ],
        "Group-Aware Nested Acc": [
            round(float(accuracy_score(y_raw, wcg_oof_preds[k])), 4)
            for k in ("hard_vote", "soft_vote", "stacking")
        ],
        "Group-Aware Brier": [
            None,
            round(float(brier_score_loss(y_raw, wcg_oof_probs["soft_vote"])), 4),
            round(float(brier_score_loss(y_raw, wcg_oof_probs["stacking"])), 4),
        ],
    }
)
ensemble_comparison

# %%
# Fit final tuned Group-Aware Soft Voting ensemble on all 891 labeled passengers
final_inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
final_estimators: list[tuple[str, Any]] = []
for name, pipe, grid in build_tuning_specs(use_wcg=True):
    gs = GridSearchCV(pipe, grid, cv=final_inner_cv, scoring="accuracy", n_jobs=-1)
    gs.fit(X_raw, y_raw)
    print(f"Tuned {name:3s} (5-fold CV Acc={gs.best_score_:.4f}): {gs.best_params_}")
    final_estimators.append((name, gs.best_estimator_))

final_ensemble = VotingClassifier(estimators=final_estimators, voting="soft")
final_ensemble.fit(X_raw, y_raw)

test_probs = np.asarray(final_ensemble.predict_proba(X_test_raw))[:, 1]
test_pred_arr = (test_probs >= 0.5).astype(int)
test_predictions = pl.Series("Survived", test_pred_arr)

print(
    f"\nTrain survival rate:          {float(y_raw.mean()):.1%}\n"
    f"Predicted test survival rate: {float(test_pred_arr.mean()):.1%}"
)
print(test_predictions.value_counts(normalize=True).sort("Survived"))

output_dir = Path("../output")
output_dir.mkdir(parents=True, exist_ok=True)
submission_path = output_dir / "submission.csv"
submit = pl.DataFrame({"PassengerId": X_test_raw["PassengerId"], "Survived": test_predictions})
submit.write_csv(submission_path)
print(f"\nSaved {len(submit)} predictions to {submission_path}")

# %% [markdown]
# ## Conclusions & Changelog
#
# ### Key pragmatic takeaways
# 1. **Pipeline discipline beats intuition:** moving all learned preprocessing inside scikit-learn `Pipeline`s and evaluating tuned ensembles with true nested CV eliminates both fold leakage and hyperparameter selection bias.
# 2. **Domain structure outperforms sparse expansion:** replacing high-cardinality `Ticket_*` and `Deck_*` one-hot columns with `FarePerPerson`, `TicketGroupSize`, `HasCabin`, `IsChild (<=12)`, `FamilyGroup`, and readable `Title` indicators improves accuracy across linear, kernel, distance, and tree models alike.
# 3. **Know your evaluation regime:** comparing `RepeatedStratifiedKFold` against `StratifiedGroupKFold` exposes the exact trade-off between strictly inductive generalization (~83% nested CV) and fold-isolated Woman-Child-Group survival (~85% nested CV on Titanic's 36.4% shared-ticket split).
#
# ### Changelog
# * **v4:** Replaced pre-CV transforms, `IsolationForest` pruning, and `encode_dummies` with a single leakage-free `TitanicPreprocessor` (`OneHotEncoder(handle_unknown="ignore")`, conditional `(Pclass, Embarked)` `Fare` imputation, `FarePerPerson`, `TicketGroupSize`, `HasCabin`, `IsChild (<=12)`, `AgeMissing`, `FamilyGroup`, targeted numeric scaling); replaced bin-biased JSD & repetitive unequal-$N$ $\chi^2$ cells with adversarial validation, KS tests, and effect sizes (ANOVA $\eta^2$, Cramér's $V$); added `LogisticRegression` and `CalibratedSVC` alongside trees & KNN; switched to 5x10 `RepeatedStratifiedKFold`, `StratifiedGroupKFold`, systematic feature ablation, true nested 5x5 CV, `StackingClassifier`, OOF permutation importance, calibration/threshold/error diagnostics, and fold-isolated Woman-Child-Group survival; removed global warning suppression and fixed font warnings.
# * **v3:** Migrated data manipulation and feature engineering from `pandas` to `polars`.
# * **v2:** Modernized for Python 3.14; replaced sample-vector JSD with bootstrap histogram/PMF JSD; fixed 1-way ANOVA (`Continuous ~ C(Group)`) and $\chi^2$ categorical analysis; added `IterativeImputer` (MICE), `Pipeline(StandardScaler(), ...)`, and `StratifiedShuffleSplit`.
# * **v1:** Initial submission.
#
# *Comments and critical feedback are always welcome.*
