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
# * [**Step 3:** Performing exploratory data analysis (visualizing data, getting intuition)](#step3)
# * [**Step 4:** Preparing the data for consumption (data cleaning, feature engineering)](#step4)
# * [**Step 5:** Modeling the data (machine learning algorithms, optimizations)](#step5)
# * [**Step 6:** Drawing conclusions](#step6)

# %% [markdown]
# ## Step 1: Defining the problem <a id="step1"></a>
#
# ### Kaggle description (as is)
# The sinking of the RMS Titanic is one of the most infamous shipwrecks in history.  On April 15, 1912, during her maiden voyage, the Titanic sank after colliding with an iceberg, killing 1502 out of 2224 passengers and crew. This sensational tragedy shocked the international community and led to better safety regulations for ships.
#
# One of the reasons that the shipwreck led to such loss of life was that there were not enough lifeboats for the passengers and crew. Although there was some element of luck involved in surviving the sinking, some groups of people were more likely to survive than others, such as women, children, and the upper-class.
#
# In this challenge, we ask you to complete the analysis of what sorts of people were likely to survive. In particular, we ask you to apply the tools of machine learning to predict which passengers survived the tragedy.
#
# ### Objective
# Predict who survived and who did not during the Titanic disaster, based on the features collected for us in the dataset: **BINARY CLASSIFICATION PROBLEM**.
#
# #### Dataset
#
# We denote our *dataset* by $(X,Y) \in \chi^m \times \{0,1\}^m$ where :
# * $\chi$ is an abstract space of feature vectors
# * $X = (x_1, ..., x_m)$ is our vector of $m$ *feature vectors* where $x_i = (x_1^{(i)},...,x_n^{(i)})$
# * $Y = (y_1, ..., y_m)$ is our vector of labels
#
# #### Goal
#
# We wish to find a good *classifier* $h$ mapping a vector in the abstract feature space to a binary output:
# $$\begin{align*}
#   h \colon \chi &\to \{0,1\}\\
#   x &\mapsto y
# \end{align*}$$
#
# *"good"* means we want to have a low *classification error (risk)* $\mathcal{R}(h) = \mathrm{P}(h(x) \neq y)$.
#
# #### Hidden goal
#
# $y$ is distributed according to a *Bernoulli distribution* ($y \in \{0,1\}$), so we write $y|x \sim \mathrm{Bernoulli}(\eta(x))$, where $\eta(x) = \mathrm{P}(y=1|x) = \mathrm{E}(y|x)$.
#
# The problem is we don't have access to the distribution of $y|x$ which makes it hard to find the perfect classifier $\eta$. Our goal is then not only to find a good classifier, but eventually to transform $x$ such that $y|x$ has a more predictable distribution for a potentially good classifier. In other words, we want our model to be able to have good generalization capabilities, as such we will apply a combination of multiple transformations on our dataset $X$.
#
# $X$ will then be mapped to a dataset $\widetilde{X}$ in a standardized feature space $\widetilde{\chi} \subseteq \mathbb{R}^d$ (zero mean and unit variance per feature inside each cross-validation pipeline).
#
# For a more in-depth look at binary classification, feel free to read those notes: https://ocw.mit.edu/courses/18-657-mathematics-of-machine-learning-fall-2015/pages/lecture-notes/.

# %% [markdown]
# ## Step 2: Gathering the data <a id="step2"></a>
# The data is available online as 3 CSV files at [https://www.kaggle.com/competitions/titanic/data](https://www.kaggle.com/competitions/titanic/data).
#
# Let's download them automatically.

# %%
import subprocess
import zipfile
from pathlib import Path

input_dir = Path("../input")
input_dir.mkdir(parents=True, exist_ok=True)

required_files = ("train.csv", "test.csv")
files_on_disk = all((input_dir / filename).is_file() for filename in required_files)

if not files_on_disk:
    # Download the files using your Kaggle credentials (~/.kaggle/kaggle.json or KAGGLE_API_TOKEN)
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
# Kaggle is providing both **train** and **test** sets, we will perform EDA for each one of them.
#
# ### 3.1. Import libraries
#
# **Visualization** is `matplotlib`/`seaborn` based, **data preprocessing** is essentially `polars` based, and **modelling** is mostly `scikit-learn` based.

# %%
# Load packages
import sys
import time
import warnings
from pathlib import Path

import IPython
import matplotlib
import numpy as np
import polars as pl
import scipy as sp
import sklearn

print("Python packages:")
print("-" * 15)
print(f"Python version: {sys.version}")
print(f"Polars version: {pl.__version__}")
print(f"matplotlib version: {matplotlib.__version__}")
print(f"NumPy version: {np.__version__}")
print(f"SciPy version: {sp.__version__}")
print(f"IPython version: {IPython.__version__}")
print(f"scikit-learn version: {sklearn.__version__}")

# Ignore warnings
warnings.filterwarnings("ignore")
print()

# Check the input directory
print("Input directory:")
print("-" * 15)
for entry in sorted(Path("../input").iterdir()):
    print(entry.name)

# %% [markdown]
# ### 3.2. Load the data modelling libraries

# %%
# Common model algorithms
from collections.abc import Mapping, Sequence
from typing import Any

import lightgbm as lgb

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
from catboost import CatBoostClassifier
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter
from sklearn import ensemble, model_selection, neighbors

# Common model helpers
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# Configure modern, clean visualization defaults
# %matplotlib inline
COLORS = {
    "ink": "#0F172A",
    "slate": "#475569",
    "muted": "#64748B",
    "grid": "#E2E8F0",
    "spine": "#CBD5E1",
    "surface": "#F8FAFC",
    "train": "#2563EB",
    "train_soft": "#60A5FA",
    "test": "#D97706",
    "test_soft": "#FBBF24",
    "survived": "#0D9488",
    "perished": "#94A3B8",
    "missing": "#E15759",
    "present": "#EEF2F6",
    "accent": "#6366F1",
}

SURVIVAL_PALETTE = {0: COLORS["perished"], 1: COLORS["survived"]}
SURVIVAL_LABELS = {0: "Did not survive", 1: "Survived"}
EMBARKED_PALETTE = {"S": "#2563EB", "C": "#0D9488", "Q": "#F59E0B"}
EMBARKED_LABELS = {"S": "Southampton (S)", "C": "Cherbourg (C)", "Q": "Queenstown (Q)"}
SEX_PALETTE = {"male": "#2563EB", "female": "#E15759"}
SEX_LABELS = {"male": "Male", "female": "Female"}
PCLASS_PALETTE = {1: "#1E3A8A", 2: "#3B82F6", 3: "#93C5FD"}
PCLASS_LABELS = {1: "1st Class", 2: "2nd Class", 3: "3rd Class"}
JSD_PALETTE = ["#2563EB", "#0D9488", "#D97706", "#6366F1"]

sns.set_theme(
    style="white",
    rc={
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "figure.dpi": 130,
        "savefig.dpi": 130,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.18,
        "figure.figsize": (11, 4.2),
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "text.color": COLORS["ink"],
        "axes.labelcolor": COLORS["slate"],
        "axes.titlecolor": COLORS["ink"],
        "axes.titlesize": 11.5,
        "axes.titleweight": "semibold",
        "axes.titlepad": 12,
        "figure.titlesize": 13,
        "figure.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.labelweight": "medium",
        "axes.labelpad": 8,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "xtick.color": COLORS["slate"],
        "ytick.color": COLORS["slate"],
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 6,
        "ytick.major.pad": 6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": COLORS["spine"],
        "axes.linewidth": 0.9,
        "axes.axisbelow": True,
        "grid.color": COLORS["grid"],
        "grid.linewidth": 0.8,
        "grid.alpha": 0.85,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "legend.title_fontsize": 9.5,
    },
)


def style_ax(
    ax: Axes,
    *,
    grid_axis: str | None = "y",
    hide_left: bool = False,
    hide_bottom: bool = False,
) -> Axes:
    """Apply clean editorial spine and grid styling to an Axes."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(not hide_left)
    ax.spines["bottom"].set_visible(not hide_bottom)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(COLORS["spine"])
        ax.spines[side].set_linewidth(0.9)
    ax.set_axisbelow(True)
    ax.grid(False)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, color=COLORS["grid"], linewidth=0.8, alpha=0.85)
    return ax


def _contrast_text_color(hex_color: str) -> str:
    """Return high-contrast ink or white text color for a hex background."""
    cleaned = hex_color.lstrip("#")
    r, g, b = (int(cleaned[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "#FFFFFF" if luminance < 0.56 else COLORS["ink"]


def _value_counts_map(series: pl.Series) -> dict[Any, int]:
    """Return a value -> count mapping for non-null entries of a Polars Series."""
    return {val: int(cnt) for val, cnt in series.drop_nulls().value_counts().iter_rows()}


def plot_survival_distributions(
    dataset: pl.DataFrame,
    feature: str,
    *,
    bins: int | str = 24,
) -> None:
    """Compare a continuous feature's distribution by survival status."""
    valid = dataset.select(feature, "Survived").drop_nulls()
    bin_edges = np.histogram_bin_edges(valid[feature].to_numpy(), bins=bins)
    medians = {
        int(outcome): float(med)
        for outcome, med in valid.group_by("Survived").agg(pl.col(feature).median()).iter_rows()
    }

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.5, 4.0), sharex=True, sharey=True, constrained_layout=True
    )
    panels = [
        (ax1, 0, "Did Not Survive", COLORS["perished"], "#475569"),
        (ax2, 1, "Survived", COLORS["survived"], "#0F766E"),
    ]
    for ax, outcome, label, fill_color, line_color in panels:
        series = valid.filter(pl.col("Survived") == outcome)[feature]
        sns.histplot(
            series,
            bins=bin_edges,
            stat="density",
            kde=True,
            ax=ax,
            color=fill_color,
            alpha=0.45,
            edgecolor="#FFFFFF",
            linewidth=0.7,
            line_kws={"linewidth": 2.0, "color": line_color},
        )
        med = medians[outcome]
        ax.axvline(med, color=line_color, linestyle="--", linewidth=1.2, alpha=0.9)
        ax.text(
            0.97,
            0.93,
            f"Median = {med:.1f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            fontweight="medium",
            color=line_color,
            bbox={
                "boxstyle": "round,pad=0.32",
                "facecolor": COLORS["surface"],
                "edgecolor": COLORS["grid"],
                "linewidth": 0.8,
            },
        )
        ax.set_title(f"{label} (n = {len(series):,})", loc="left")
        ax.set_xlabel(feature)
        style_ax(ax, grid_axis="y")

    ax1.set_ylabel("Density")
    ax2.set_ylabel("")
    fig.suptitle(f"{feature} Distribution by Survival Status", x=0.01, ha="left")


def plot_train_test_dist(
    train: pl.DataFrame,
    test: pl.DataFrame,
    feature: str,
    *,
    discrete: bool = False,
    bins: int | str = 25,
) -> None:
    """Compare Train vs. Test marginal distributions on shared scales."""
    train_vals = train[feature].drop_nulls()
    test_vals = test[feature].drop_nulls()

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.5, 4.0), sharex=True, sharey=True, constrained_layout=True
    )

    if discrete:
        max_val = int(
            max(
                train.select(pl.col(feature).max()).item(),
                test.select(pl.col(feature).max()).item(),
            )
        )
        categories = list(range(max_val + 1))
        train_counts = _value_counts_map(train_vals)
        test_counts = _value_counts_map(test_vals)
        train_props = np.array(
            [train_counts.get(c, 0) / len(train_vals) for c in categories], dtype=float
        )
        test_props = np.array(
            [test_counts.get(c, 0) / len(test_vals) for c in categories], dtype=float
        )
        ymax = float(max(train_props.max(), test_props.max())) * 1.18

        for ax, props, count, split_name, color in [
            (ax1, train_props, len(train_vals), "Train Set", COLORS["train"]),
            (ax2, test_props, len(test_vals), "Test Set", COLORS["test"]),
        ]:
            bars = ax.bar(
                categories,
                props,
                width=0.66,
                color=color,
                alpha=0.86,
                edgecolor="#FFFFFF",
                linewidth=0.8,
            )
            for bar, val in zip(bars, props, strict=True):
                if val >= 0.01:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        val + ymax * 0.02,
                        f"{val:.1%}",
                        ha="center",
                        va="bottom",
                        fontsize=8.5,
                        color=COLORS["slate"],
                    )
            ax.set_xticks(categories)
            ax.set_ylim(0, ymax)
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            ax.set_title(f"{split_name} (n = {count:,})", loc="left")
            ax.set_xlabel(feature)
            style_ax(ax, grid_axis="y")

        ax1.set_ylabel("Share of passengers")
        ax2.set_ylabel("")
    else:
        combined = np.concatenate([train_vals.to_numpy(), test_vals.to_numpy()])
        bin_edges = np.histogram_bin_edges(combined, bins=bins)
        train_med = float(train.select(pl.col(feature).median()).item())
        test_med = float(test.select(pl.col(feature).median()).item())
        for ax, vals, med, split_name, color in [
            (ax1, train_vals, train_med, "Train Set", COLORS["train"]),
            (ax2, test_vals, test_med, "Test Set", COLORS["test"]),
        ]:
            sns.histplot(
                vals,
                bins=bin_edges,
                stat="density",
                kde=True,
                ax=ax,
                color=color,
                alpha=0.35,
                edgecolor="#FFFFFF",
                linewidth=0.7,
                line_kws={"linewidth": 2.0, "color": color},
            )
            ax.axvline(med, color=color, linestyle="--", linewidth=1.2, alpha=0.9)
            ax.text(
                0.97,
                0.93,
                f"Median = {med:.1f}",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=9,
                fontweight="medium",
                color=color,
                bbox={
                    "boxstyle": "round,pad=0.32",
                    "facecolor": COLORS["surface"],
                    "edgecolor": COLORS["grid"],
                    "linewidth": 0.8,
                },
            )
            ax.set_title(f"{split_name} (n = {len(vals):,})", loc="left")
            ax.set_xlabel(feature)
            style_ax(ax, grid_axis="y")

        ax1.set_ylabel("Density")
        ax2.set_ylabel("")

    fig.suptitle(f"{feature} Distribution: Train vs. Test", x=0.01, ha="left")


def plot_survival_rate(
    dataset: pl.DataFrame,
    feature: str,
    *,
    order: Sequence[Any] | None = None,
    labels: Mapping[Any, str] | None = None,
    title: str | None = None,
) -> None:
    """Plot survival probability by category with 95% CI, sample sizes, and overall baseline."""
    valid = dataset.select(feature, "Survived").drop_nulls()
    cats = list(order) if order is not None else sorted(valid[feature].unique().to_list())
    stats = valid.group_by(feature).agg(
        pl.col("Survived").mean().alias("mean"),
        pl.len().alias("count"),
    )
    means_map: dict[Any, float] = {}
    counts_map: dict[Any, int] = {}
    for cat, mean, cnt in stats.select(feature, "mean", "count").iter_rows():
        means_map[cat] = float(mean)
        counts_map[cat] = int(cnt)
    baseline = float(valid.select(pl.col("Survived").mean()).item())

    bar_colors = [
        COLORS["survived"] if means_map.get(c, 0.0) >= baseline else COLORS["perished"]
        for c in cats
    ]
    bar_width = 0.42 if len(cats) <= 2 else (0.5 if len(cats) == 3 else 0.6)

    _, ax = plt.subplots(figsize=(10.5, 4.2), constrained_layout=True)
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
        err_kws={"color": COLORS["ink"], "linewidth": 1.35, "alpha": 0.72},
        capsize=0.08,
        width=bar_width,
        edgecolor="#FFFFFF",
        linewidth=0.8,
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
        color=COLORS["slate"],
        linestyle="--",
        linewidth=1.15,
        alpha=0.85,
        zorder=2,
    )

    for idx, cat in enumerate(cats):
        rate = means_map.get(cat, 0.0)
        top = max(rate, ci_tops.get(idx, rate))
        ax.text(
            idx,
            top + 0.028,
            f"{rate:.1%}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="semibold",
            color=COLORS["ink"] if rate >= baseline else COLORS["slate"],
            bbox={"facecolor": "#FFFFFF", "edgecolor": "none", "pad": 1.0, "alpha": 0.92},
            zorder=5,
        )

    tick_labels = [
        f"{labels[c] if labels and c in labels else c}\n(n={counts_map.get(c, 0):,})" for c in cats
    ]
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(tick_labels)
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_xlabel(feature)
    ax.set_ylabel("Survival rate (95% CI)")
    ax.set_title(title or f"Survival Rate by {feature}", loc="left", pad=14)
    ax.legend(
        handles=[
            Patch(facecolor=COLORS["survived"], label="At or above avg"),
            Patch(facecolor=COLORS["perished"], label="Below avg"),
            Line2D(
                [0],
                [0],
                color=COLORS["slate"],
                linestyle="--",
                linewidth=1.2,
                label=f"Overall avg ({baseline:.1%})",
            ),
        ],
        loc="lower right",
        bbox_to_anchor=(1.0, 1.02),
        ncol=3,
        handlelength=1.4,
        columnspacing=1.1,
    )
    style_ax(ax, grid_axis="y")


def plot_jsd_comparison(data: Mapping[str, Sequence[float]], *, title: str) -> None:
    """Plot horizontal bootstrap Jensen-Shannon divergence boxplots with median annotations."""
    jsd_df = pl.DataFrame({k: list(v) for k, v in data.items()})
    height = max(3.2, 1.1 + 0.72 * jsd_df.width)
    _, ax = plt.subplots(figsize=(10.5, height), constrained_layout=True)

    sns.boxplot(
        data=jsd_df.to_dict(as_series=False),
        ax=ax,
        orient="h",
        width=0.52,
        linewidth=1.1,
        palette=JSD_PALETTE[: jsd_df.width],
        saturation=1.0,
        boxprops={"alpha": 0.82, "edgecolor": COLORS["slate"]},
        medianprops={"color": COLORS["ink"], "linewidth": 1.8},
        whiskerprops={"color": COLORS["slate"], "linewidth": 1.0},
        capprops={"color": COLORS["slate"], "linewidth": 1.0},
        flierprops={
            "marker": "o",
            "markersize": 3.5,
            "markerfacecolor": COLORS["muted"],
            "markeredgecolor": "none",
            "alpha": 0.45,
        },
    )

    xmax = float(jsd_df.select(pl.max_horizontal(pl.all().max())).item())
    medians = jsd_df.select(pl.all().median()).row(0)
    ax.set_xlim(0, xmax * 1.24)
    for idx, med in enumerate(medians):
        ax.text(
            xmax * 1.03,
            idx,
            f"median = {float(med):.4f}",
            ha="left",
            va="center",
            fontsize=8.8,
            color=COLORS["slate"],
        )

    ax.set_xlabel("Jensen-Shannon divergence (nats)")
    ax.set_ylabel("")
    ax.set_title(title, loc="left")
    style_ax(ax, grid_axis="x")


def plot_bivariate_scatter(
    dataset: pl.DataFrame,
    x: str,
    y: str,
    *,
    x_jitter: float = 0.0,
    y_jitter: float = 0.0,
    title: str | None = None,
) -> None:
    """Plot a clean bivariate scatter colored semantically by survival status."""
    valid = dataset.select(x, y, "Survived").drop_nulls()
    rng = np.random.default_rng(42)
    x_vals = valid[x].cast(pl.Float64).to_numpy()
    y_vals = valid[y].cast(pl.Float64).to_numpy()
    if x_jitter:
        x_vals = x_vals + rng.uniform(-x_jitter, x_jitter, size=len(x_vals))
    if y_jitter:
        y_vals = y_vals + rng.uniform(-y_jitter, y_jitter, size=len(y_vals))

    survived_mask = valid["Survived"].to_numpy() == 1
    _, ax = plt.subplots(figsize=(10.5, 4.4), constrained_layout=True)

    ax.scatter(
        x_vals[~survived_mask],
        y_vals[~survived_mask],
        color=COLORS["perished"],
        alpha=0.55,
        s=34,
        edgecolors="#FFFFFF",
        linewidths=0.45,
        label=SURVIVAL_LABELS[0],
        zorder=2,
    )
    ax.scatter(
        x_vals[survived_mask],
        y_vals[survived_mask],
        color=COLORS["survived"],
        alpha=0.82,
        s=38,
        edgecolors="#FFFFFF",
        linewidths=0.45,
        label=SURVIVAL_LABELS[1],
        zorder=3,
    )

    if x_jitter:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if y_jitter:
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))

    ax.set_xlabel(f"{x} (jittered)" if x_jitter else x)
    ax.set_ylabel(f"{y} (jittered)" if y_jitter else y)
    ax.set_title(title or f"{x} vs. {y} by Survival Status", loc="left", pad=14)
    ax.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.02),
        ncol=2,
        markerscale=1.15,
        handletextpad=0.4,
    )
    style_ax(ax, grid_axis="both")


def plot_train_test_boxplot(
    train: pl.DataFrame,
    test: pl.DataFrame,
    x: str,
    y: str,
    *,
    order: Sequence[Any] | None = None,
    labels: Mapping[Any, str] | None = None,
) -> None:
    """Compare grouped boxplots across Train and Test sets on a shared y-axis."""
    cats = (
        list(order)
        if order is not None
        else sorted(
            set(train[x].drop_nulls().unique().to_list())
            | set(test[x].drop_nulls().unique().to_list())
        )
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True, constrained_layout=True)
    common_kws: dict[str, Any] = {
        "order": cats,
        "width": 0.52,
        "linewidth": 1.0,
        "saturation": 1.0,
        "boxprops": {"alpha": 0.78, "edgecolor": COLORS["slate"]},
        "medianprops": {"color": COLORS["ink"], "linewidth": 1.8},
        "whiskerprops": {"color": COLORS["slate"], "linewidth": 1.0},
        "capprops": {"color": COLORS["slate"], "linewidth": 1.0},
        "flierprops": {
            "marker": "o",
            "markersize": 3.5,
            "markerfacecolor": COLORS["muted"],
            "markeredgecolor": "none",
            "alpha": 0.45,
        },
    }

    for ax, split_df, split_name, color in [
        (ax1, train, "Train Set", COLORS["train_soft"]),
        (ax2, test, "Test Set", COLORS["test_soft"]),
    ]:
        sns.boxplot(
            data=split_df.select(x, y).to_dict(as_series=False),
            x=x,
            y=y,
            ax=ax,
            color=color,
            **common_kws,
        )
        if labels is not None:
            ax.set_xticks(range(len(cats)))
            ax.set_xticklabels([labels.get(c, str(c)) for c in cats])
        ax.set_title(split_name, loc="left")
        ax.set_xlabel(x)
        style_ax(ax, grid_axis="y")

    ax1.set_ylabel(y)
    ax2.set_ylabel("")
    fig.suptitle(f"{y} by {x}: Train vs. Test", x=0.01, ha="left")


def plot_categorical_split(
    train: pl.DataFrame,
    test: pl.DataFrame,
    feature: str,
    *,
    order: Sequence[Any],
    labels: Mapping[Any, str] | None = None,
) -> None:
    """Compare categorical feature proportions across Train and Test sets."""
    train_map = _value_counts_map(train[feature])
    test_map = _value_counts_map(test[feature])
    train_counts = np.array([train_map.get(c, 0) for c in order], dtype=int)
    test_counts = np.array([test_map.get(c, 0) for c in order], dtype=int)
    train_props = train_counts / train_counts.sum()
    test_props = test_counts / test_counts.sum()
    xmax = float(max(train_props.max(), test_props.max())) * 1.32

    display_labels = [labels.get(c, str(c)) if labels else str(c) for c in order]
    y_pos = np.arange(len(order))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.5, 3.4), sharex=True, sharey=True, constrained_layout=True
    )
    for ax, counts, props, split_name, color in [
        (ax1, train_counts, train_props, "Train Set", COLORS["train"]),
        (ax2, test_counts, test_props, "Test Set", COLORS["test"]),
    ]:
        ax.barh(
            y_pos,
            props,
            height=0.54,
            color=color,
            alpha=0.86,
            edgecolor="#FFFFFF",
            linewidth=0.8,
        )
        for y_idx, (cnt, pct) in enumerate(zip(counts, props, strict=True)):
            ax.text(
                pct + xmax * 0.02,
                y_idx,
                f"{int(cnt):,} ({pct:.1%})",
                ha="left",
                va="center",
                fontsize=9,
                color=COLORS["slate"],
            )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(display_labels)
        ax.set_xlim(0, xmax)
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.set_xlabel("Share of passengers")
        ax.set_title(f"{split_name} (n = {int(counts.sum()):,})", loc="left")
        style_ax(ax, grid_axis="x")

    ax1.invert_yaxis()
    fig.suptitle(f"{feature} Distribution: Train vs. Test", x=0.01, ha="left")


X_TICK_LABELS: dict[str, Mapping[Any, str]] = {
    "Embarked": EMBARKED_LABELS,
    "Sex": SEX_LABELS,
    "Pclass": PCLASS_LABELS,
}


def plot_stacked_proportion(
    dataset: pl.DataFrame,
    variable: str,
    stack_col: str,
    categories: Sequence[Any],
    palette: Mapping[Any, str],
    *,
    category_labels: Mapping[Any, str] | None = None,
    split: str = "",
) -> None:
    """Plot a 100% stacked composition bar chart with direct segment labels and sample sizes."""
    valid = dataset.select(variable, stack_col).drop_nulls()
    groups = sorted(valid[variable].unique().to_list())
    summary = (
        valid.group_by(variable, stack_col)
        .len()
        .with_columns(pl.col("len").sum().over(variable).alias("total"))
        .with_columns((pl.col("len") / pl.col("total")).alias("prop"))
    )
    pair_props: dict[tuple[Any, Any], float] = {}
    totals_map: dict[Any, int] = {}
    for grp, cat, total, prop in summary.select(variable, stack_col, "total", "prop").iter_rows():
        pair_props[(grp, cat)] = float(prop)
        totals_map[grp] = int(total)
    x_pos = np.arange(len(groups))
    bottom = np.zeros(len(groups), dtype=float)
    bar_width = 0.44 if len(groups) <= 2 else (0.52 if len(groups) == 3 else 0.6)

    _, ax = plt.subplots(figsize=(10.5, 4.1), constrained_layout=True)
    for cat in categories:
        vals = np.array(
            [pair_props.get((g, cat), 0.0) for g in groups],
            dtype=float,
        )
        color = palette[cat]
        label = category_labels[cat] if category_labels and cat in category_labels else str(cat)
        ax.bar(
            x_pos,
            vals,
            bottom=bottom,
            width=bar_width,
            color=color,
            edgecolor="#FFFFFF",
            linewidth=1.4,
            label=label,
        )
        text_color = _contrast_text_color(color)
        for idx, (b_val, seg) in enumerate(zip(bottom, vals, strict=True)):
            if seg >= 0.08:
                ax.text(
                    idx,
                    b_val + seg / 2,
                    f"{seg:.0%}",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    fontweight="semibold",
                    color=text_color,
                )
        bottom = bottom + vals

    x_labels = X_TICK_LABELS.get(variable)
    tick_labels = [
        f"{x_labels[val] if x_labels and val in x_labels else val}\n(n={totals_map[val]:,})"
        for val in groups
    ]
    ax.set_xticks(x_pos)
    ax.set_xticklabels(tick_labels)
    ax.set_ylim(0, 1.02)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_xlabel(variable)
    ax.set_ylabel("Share of passengers")
    suffix = f" ({split})" if split else ""
    ax.set_title(f"{stack_col} Composition by {variable}{suffix}", loc="left", pad=14)
    ax.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.02),
        ncol=len(categories),
        handlelength=1.1,
        columnspacing=1.1,
    )
    style_ax(ax, grid_axis="y")

# %% [markdown]
# ### 3.3 Meet the data
#
# The dataset is briefly described here: [https://www.kaggle.com/competitions/titanic/data](https://www.kaggle.com/competitions/titanic/data)
#
# It is composed of **10 independent (feature) variables**, **1 passenger identifier** (`PassengerId`, kept as an identifier column rather than a model feature), and **1 dependent variable** (`Survived`).
#
# **Variable description**
#
# |Variable|Definition|Key|Type|
# |--------|----------|---|----|
# |**Survived**|Survival|0 = No, 1 = Yes|**CATEGORICAL**|
# |**Pclass**|Ticket class|1 = 1st, 2 = 2nd, 3 = 3rd|**ORDINAL**|
# |**Name**|Passenger's name|N/A|**MIXED**|
# |**Sex**|Passenger's sex|N/A|**CATEGORICAL**|
# |**Age**|Passenger's age|N/A|**CONTINUOUS**|
# |**SibSp**|# of siblings / spouses aboard the Titanic|N/A|**DISCRETE**|
# |**Parch**|# of parents / children aboard the Titanic|N/A|**DISCRETE**|
# |**Ticket**|Ticket number|N/A|**MIXED**|
# |**Fare**|Passenger fare|N/A|**CONTINUOUS**|
# |**Cabin**|Cabin number|N/A|**MIXED**|
# |**Embarked**|Port of embarkation|C = Cherbourg, Q = Queenstown, S = Southampton|**CATEGORICAL**|

# %%
train_df = pl.read_csv("../input/train.csv")
test_df = pl.read_csv("../input/test.csv")

# %% [markdown]
# #### Samples

# %%
train_df.sample(10)

# %% [markdown]
# #### Simple statistics from the train set
# 891 samples.

# %%
train_df.describe()

# %% [markdown]
# #### Simple statistics from the test set
# 418 samples.

# %%
test_df.describe()


# %% [markdown]
# 891 training samples to predict 418 test samples is a **2.13** ratio (~68% / 32% split); with fewer than 900 labeled rows, there is a high risk of overfitting the train set.

# %% [markdown]
# ### 3.4 Missing data
# Let's have a quick look at missing data on both sets.

# %%
def plot_missing_values(dataset: pl.DataFrame, *, split: str = "") -> None:
    """Plot the proportion of missing vs. present values per feature of a dataset.

    :param dataset: Polars DataFrame
    :param split: optional split label for the title (e.g. "Train Set")
    """
    null_means = dataset.select(pl.exclude("PassengerId").is_null().mean())
    columns = null_means.columns
    missing_pct = null_means.to_numpy().ravel().astype(float)
    present_pct = 1.0 - missing_pct
    x_pos = np.arange(len(columns))

    _, ax = plt.subplots(figsize=(11.5, 4.0), constrained_layout=True)
    ax.bar(
        x_pos,
        missing_pct,
        width=0.62,
        color=COLORS["missing"],
        linewidth=0,
        label="Missing",
    )
    ax.bar(
        x_pos,
        present_pct,
        bottom=missing_pct,
        width=0.62,
        color=COLORS["present"],
        linewidth=0,
        label="Present",
    )

    for idx, pct in enumerate(missing_pct):
        if pct > 0:
            ax.text(
                idx,
                min(pct + 0.03, 0.94),
                f"{pct:.1%}",
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="semibold",
                color=COLORS["missing"],
            )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(columns)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_ylabel("Share of rows")
    suffix = f" - {split}" if split else ""
    ax.set_title(
        f"Missing Data by Feature{suffix} (n = {len(dataset):,})",
        loc="left",
        pad=14,
    )
    ax.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.02),
        ncol=2,
        handlelength=1.1,
        columnspacing=1.1,
    )
    style_ax(ax, grid_axis="y")


# %% [markdown]
# #### Train set

# %%
train_df.null_count()

# %%
plot_missing_values(train_df, split="Train Set")

# %% [markdown]
# #### Test set

# %%
test_df.null_count()

# %%
plot_missing_values(test_df, split="Test Set")

# %% [markdown]
# `Age` and `Cabin` have quite a lot of missing values in both datasets, we will have to deal with those later.

# %% [markdown]
# ### 3.5 Exploring numerical features
# Let's plot the **Pearson's correlation matrix** of the raw numerical features to get a sense of linear correlations between them.
#
# The coefficients of the matrix for variables $X$ and $Y$ are computed as follows:
#
# $$\rho _{X,Y}={\frac {\operatorname {cov} (X,Y)}{\sigma _{X}\sigma _{Y}}}={\frac {\operatorname {E} [(X-\mu _{X})(Y-\mu _{Y})]}{\sigma _{X}\sigma _{Y}}}$$
#
# It means that variables show a strong linear correlation if the absolute value of the coefficient is close to one.

# %%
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


def corr_value(corr_df: pl.DataFrame, col_a: str, col_b: str) -> float:
    """Look up a pairwise Pearson correlation entry from a pairwise_corr DataFrame."""
    return float(corr_df.filter(pl.col("feature") == col_a)[col_b].item())


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), constrained_layout=True)

train_num_cols = ["Age", "Fare", "Parch", "SibSp", "Survived"]
test_num_cols = ["Age", "Fare", "Parch", "SibSp"]

corr_train = pairwise_corr(train_df, train_num_cols)
corr_test = pairwise_corr(test_df, test_num_cols)

# Slice off the empty diagonal row/column for crisp lower-triangle matrices
corr_train_lower = corr_train.drop("feature").to_numpy()[1:, :-1]
corr_test_lower = corr_test.drop("feature").to_numpy()[1:, :-1]
mask_train = np.triu(np.ones_like(corr_train_lower, dtype=bool), k=1)
mask_test = np.triu(np.ones_like(corr_test_lower, dtype=bool), k=1)

# Modern blue-to-coral diverging colormap on a shared symmetric scale
cmap = sns.diverging_palette(225, 12, s=82, l=52, as_cmap=True)
heatmap_kws = {
    "cmap": cmap,
    "vmin": -0.5,
    "vmax": 0.5,
    "center": 0.0,
    "square": True,
    "linewidths": 2.5,
    "linecolor": "#FFFFFF",
    "annot": True,
    "fmt": ".2f",
    "annot_kws": {"size": 10.5, "weight": "semibold"},
    "cbar_kws": {"shrink": 0.72, "aspect": 22, "pad": 0.04, "label": "Pearson r"},
}

sns.heatmap(
    corr_train_lower,
    ax=ax1,
    mask=mask_train,
    xticklabels=train_num_cols[:-1],
    yticklabels=train_num_cols[1:],
    **heatmap_kws,
)
ax1.set_title("Train Set", loc="left")
ax1.tick_params(axis="y", rotation=0)
if ax1.collections and ax1.collections[0].colorbar is not None:
    ax1.collections[0].colorbar.outline.set_visible(False)

sns.heatmap(
    corr_test_lower,
    ax=ax2,
    mask=mask_test,
    xticklabels=test_num_cols[:-1],
    yticklabels=test_num_cols[1:],
    **heatmap_kws,
)
ax2.set_title("Test Set", loc="left")
ax2.tick_params(axis="y", rotation=0)
if ax2.collections and ax2.collections[0].colorbar is not None:
    ax2.collections[0].colorbar.outline.set_visible(False)

fig.suptitle("Pearson Correlation Matrix - Raw Numerical Features", x=0.01, ha="left")

# %% [markdown]
# Three remarks:
# * among these four numerical features, `Fare` has the strongest linear correlation with `Survived` (`0.26`), making it an informative predictor (ordinal `Pclass`, analyzed below, has `-0.34`) ;
# * `Parch` and `SibSp` show a moderate positive linear correlation (`0.41` on train, `0.31` on test), so it might be a good idea to combine those features ;
# * `Age` shows noticeably different correlation coefficients between the train set and the test set (including with `Fare`: `0.10` on train vs. `0.34` on test).
#
# Because of that last remark, we will try to get more insights by computing the **Jensen-Shannon divergence** (in nats) between the empirical feature distributions of the train set and the test set via bootstrap resampling over shared bins/categories. It is a symmetric, bounded measure of divergence between two probability distributions based on the **Kullback-Leibler divergence** well-known in information theory.
#
# It is defined as:
#
# $${{\rm {JSD}}}(P\parallel Q)={\frac  {1}{2}}D_{\mathrm {KL}}(P\parallel M)+{\frac  {1}{2}}D_{\mathrm {KL}}(Q\parallel M)$$
#
# where $M={\frac  {1}{2}}(P+Q)$ and $D_{\mathrm {KL}}$ is the KL divergence.

# %%
from scipy.spatial.distance import jensenshannon


def JSD(P, Q, *, discrete=False, bins="fd", n_iter=1000, seed=42):
    """Bootstrap the Jensen-Shannon divergence (in nats) between two 1D samples.

    :param P: observations from sample 1
    :param Q: observations from sample 2
    :param discrete: whether the feature takes discrete category/count values
    :param bins: histogram binning rule when discrete is False
    :param n_iter: number of bootstrap resamples
    :param seed: random seed for reproducibility
    :return: list of bootstrap JSD values (in nats)
    """
    rng = np.random.default_rng(seed)
    p_arr = np.asarray(P)
    q_arr = np.asarray(Q)

    if discrete:
        categories = np.union1d(np.unique(p_arr), np.unique(q_arr))
        results = []
        for _ in range(n_iter):
            p_sample = rng.choice(p_arr, size=len(p_arr), replace=True)
            q_sample = rng.choice(q_arr, size=len(q_arr), replace=True)
            p_prob = np.array([(p_sample == c).sum() for c in categories], dtype=float) / len(
                p_sample
            )
            q_prob = np.array([(q_sample == c).sum() for c in categories], dtype=float) / len(
                q_sample
            )
            results.append(float(jensenshannon(p_prob, q_prob) ** 2))
        return results

    edges = np.histogram_bin_edges(np.concatenate([p_arr, q_arr]), bins=bins)
    results = []
    for _ in range(n_iter):
        p_sample = rng.choice(p_arr, size=len(p_arr), replace=True)
        q_sample = rng.choice(q_arr, size=len(q_arr), replace=True)
        p_hist, _ = np.histogram(p_sample, bins=edges)
        q_hist, _ = np.histogram(q_sample, bins=edges)
        p_prob = p_hist / p_hist.sum()
        q_prob = q_hist / q_hist.sum()
        results.append(float(jensenshannon(p_prob, q_prob) ** 2))

    return results


# %% [markdown]
# ### Univariate analysis
# Let's first analyze features individually.
#
# #### Age

# %%
# Age vs Survived
plot_survival_distributions(train_df, "Age", bins=24)

# %% [markdown]
# Even though it just looks like sums of Gaussian distributions, we can clearly observe the impact of `Age` on `Survival` with *very young passengers* and *probably parents passengers* having more chance to survive. (remember that about 20% of the data is missing)
#
# Let's now see how the test set is distributed compared to the train set.

# %%
# Train set vs Test set
plot_train_test_dist(train_df, test_df, "Age", bins=24)

# %% [markdown]
# Passengers aged 20-30 make up **41.9%** of known test-set ages and have a **35.5%** training survival rate (close to the 38.4% overall baseline), so `Age` alone offers limited linear separation outside young children.
#
# Let's compute the JS divergence for `Age`, we will compare this value later with other features.

# %%
age_jsd = JSD(train_df["Age"].drop_nulls().to_numpy(), test_df["Age"].drop_nulls().to_numpy())
print("Jensen-Shannon divergence of Age:", np.mean(age_jsd))
print("Standard deviation:", np.std(age_jsd))

# %% [markdown]
# **Conclusion:** to use `Age`, we will have to impute 20% missing data (not that easy), create bins to avoid overfitting and/or mix it with other features.

# %% [markdown]
# #### Fare

# %%
# Fare vs Survived
plot_survival_distributions(train_df, "Fare", bins=30)

# %%
_, ax = plt.subplots(figsize=(11, 4.0), constrained_layout=True)

sns.histplot(
    train_df["Fare"],
    ax=ax,
    bins=35,
    kde=True,
    stat="density",
    color=COLORS["train"],
    alpha=0.35,
    edgecolor="#FFFFFF",
    linewidth=0.7,
    line_kws={"linewidth": 2.2, "color": COLORS["train"]},
)
fare_med_raw, fare_skew_raw = train_df.select(
    median=pl.col("Fare").median(),
    skew=pl.col("Fare").skew(bias=False),
).row(0)
fare_med = float(fare_med_raw)
fare_skew = float(fare_skew_raw)
ax.axvline(fare_med, color=COLORS["train"], linestyle="--", linewidth=1.2, alpha=0.9)
ax.text(
    0.98,
    0.92,
    f"Skewness = {fare_skew:.2f}\nMedian = {fare_med:.2f}",
    transform=ax.transAxes,
    ha="right",
    va="top",
    fontsize=9.5,
    fontweight="medium",
    color=COLORS["ink"],
    bbox={
        "boxstyle": "round,pad=0.4",
        "facecolor": COLORS["surface"],
        "edgecolor": COLORS["grid"],
        "linewidth": 0.9,
    },
)
ax.set_xlabel("Fare")
ax.set_ylabel("Density")
ax.set_title("Raw Fare Distribution (Train Set)", loc="left")
style_ax(ax, grid_axis="y")

# %% [markdown]
# The `Fare` feature is right-skewed, if we want to make discriminant bins we'll have to address this concern later.
#
# The skewness of a random variable $X$ is the third standardized moment $\gamma _{1}$, defined as:
#
# $${\displaystyle \gamma _{1}=\operatorname {E} \left[\left({\frac {X-\mu }{\sigma }}\right)^{3}\right]={\frac {\mu _{3}}{\sigma ^{3}}}={\frac {\operatorname {E} \left[(X-\mu )^{3}\right]}{\ \ \ (\operatorname {E} \left[(X-\mu )^{2}\right])^{3/2}}}={\frac {\kappa _{3}}{\kappa _{2}^{3/2}}}}$$
#
# Let's now see how the test set is distributed compared to the train set.

# %%
# Train set vs Test set
plot_train_test_dist(train_df, test_df, "Fare", bins=30)

# %% [markdown]
# `Fare` looks almost evenly distributed between the train set and the test set.
#
# Let's compute the JS divergence for `Fare`, we will compare this value later with other features.

# %%
fare_jsd = JSD(train_df["Fare"].drop_nulls().to_numpy(), test_df["Fare"].drop_nulls().to_numpy())
print("Jensen-Shannon divergence of Fare:", np.mean(fare_jsd))
print("Standard deviation:", np.std(fare_jsd))

# %% [markdown]
# **Conclusion:** to use `Fare`, we will have to impute 1 missing value, fix the tailed distribution and create bins to avoid overfitting and/or mix it with other features.

# %% [markdown]
# #### Parch

# %%
# Parch vs Survived
plot_survival_rate(train_df, "Parch")

# %% [markdown]
# At first glance, passengers with a small family aboard (`Parch` = 1 or 2) had higher survival rates than solo travelers, though `Parch` = 3 and 5 have wide 95% confidence intervals due to tiny sample sizes ($n = 5$ each).
#
# Let's now see how the test set is distributed compared to the training set.

# %%
# Train set vs Test set
plot_train_test_dist(train_df, test_df, "Parch", discrete=True)

# %% [markdown]
# `Parch` is closely aligned in overall marginal distribution between both sets (with minor differences only in rare large-family counts such as `Parch = 9` in the test set).
#
# Let's compute the discrete JS divergence for `Parch`, we will compare this value later with other features.

# %%
parch_jsd = JSD(train_df["Parch"].to_numpy(), test_df["Parch"].to_numpy(), discrete=True)
print("Jensen-Shannon divergence of Parch:", np.mean(parch_jsd))
print("Standard deviation:", np.std(parch_jsd))

# %% [markdown]
# **Conclusion:** we can use `Parch` as is or mix it with other features.

# %% [markdown]
# #### SibSp

# %%
# SibSp feature vs Survived
plot_survival_rate(train_df, "SibSp")

# %% [markdown]
# Passengers traveling with **1 or 2** siblings/spouses (`53.6%` and `46.4%` survival) had a higher chance of survival than solo travelers (`SibSp = 0`, `34.5%`) or larger families (`SibSp >= 3`, $\le 25\%$).
#
# Let's now see how the test set is distributed compared to the training set.

# %%
# Train set vs Test set
plot_train_test_dist(train_df, test_df, "SibSp", discrete=True)

# %% [markdown]
# `SibSp` is likewise very closely distributed between the train set and the test set.
#
# Let's compute the discrete JS divergence for `SibSp`, we will compare this value later with other features.

# %%
sibsp_jsd = JSD(train_df["SibSp"].to_numpy(), test_df["SibSp"].to_numpy(), discrete=True)
print("Jensen-Shannon divergence of SibSp:", np.mean(sibsp_jsd))
print("Standard deviation:", np.std(sibsp_jsd))

# %% [markdown]
# **Conclusion:** we can use `SibSp` as is or mix it with other features.

# %% [markdown]
# #### Differences between the distributions of the train set and the test set
# By looking at the JS divergence, we can tell how the distributions of individual features differ: continuous `Fare` and `Age` exhibit higher train-test divergence than discrete `Parch` and `SibSp`. Keep in mind that some sampling divergence is expected on finite splits.

# %%
plot_jsd_comparison(
    {"Age": age_jsd, "Fare": fare_jsd, "Parch": parch_jsd, "SibSp": sibsp_jsd},
    title="Bootstrap Jensen-Shannon Divergence: Numerical Features",
)

# %% [markdown]
# ### Bivariate analysis
# Let's then see if there is an impact of a feature on another.
#
# #### Age vs Fare

# %%
plot_bivariate_scatter(train_df, "Age", "Fare")

# %%
fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(11.5, 4.3), sharex=True, sharey=True, constrained_layout=True
)

sns.regplot(
    x="Age",
    y="Fare",
    ax=ax1,
    data=train_df,
    color=COLORS["train"],
    scatter_kws={"alpha": 0.42, "s": 28, "edgecolors": "#FFFFFF", "linewidths": 0.4},
    line_kws={"linewidth": 2.2},
)
ax1.set_title(f"Train Set (r = {corr_value(corr_train, 'Age', 'Fare'):.2f})", loc="left")
style_ax(ax1, grid_axis="both")

sns.regplot(
    x="Age",
    y="Fare",
    ax=ax2,
    data=test_df,
    color=COLORS["test"],
    scatter_kws={"alpha": 0.42, "s": 28, "edgecolors": "#FFFFFF", "linewidths": 0.4},
    line_kws={"linewidth": 2.2},
)
ax2.set_title(f"Test Set (r = {corr_value(corr_test, 'Age', 'Fare'):.2f})", loc="left")
ax2.set_ylabel("")
style_ax(ax2, grid_axis="both")

fig.suptitle("Age vs. Fare Linear Trend: Train vs. Test", x=0.01, ha="left")

# %%
print("PCC for the train set: ", corr_value(corr_train, "Age", "Fare"))
print("PCC for the test set: ", corr_value(corr_test, "Age", "Fare"))

# %% [markdown]
# **Conclusion:** `Age` and `Fare` tend to be much more linearly correlated on the test set than on the train set (remember that the `Fare` distribution is skewed though).

# %% [markdown]
# #### Age vs Parch

# %%
plot_bivariate_scatter(train_df, "Age", "Parch", y_jitter=0.12)

# %%
plot_train_test_boxplot(train_df, test_df, "Parch", "Age")

# %%
print("PCC for the train set: ", corr_value(corr_train, "Age", "Parch"))
print("PCC for the test set: ", corr_value(corr_test, "Age", "Parch"))

# %% [markdown]
# **Conclusion:** there are noticeable differences on the distributions of those features between the train set and the test set. It can be stabilized by making age bins though.

# %% [markdown]
# #### Fare vs Parch

# %%
plot_bivariate_scatter(train_df, "Fare", "Parch", y_jitter=0.12)

# %%
plot_train_test_boxplot(train_df, test_df, "Parch", "Fare")

# %%
print("PCC for the train set: ", corr_value(corr_train, "Fare", "Parch"))
print("PCC for the test set: ", corr_value(corr_test, "Fare", "Parch"))

# %% [markdown]
# **Conclusion:** although they have similar correlation coefficients, distributions differ between both sets.

# %% [markdown]
# #### Fare vs SibSp

# %%
plot_bivariate_scatter(train_df, "Fare", "SibSp", y_jitter=0.12)

# %%
plot_train_test_boxplot(train_df, test_df, "SibSp", "Fare")

# %%
print("PCC for the train set: ", corr_value(corr_train, "Fare", "SibSp"))
print("PCC for the test set: ", corr_value(corr_test, "Fare", "SibSp"))

# %% [markdown]
# **Conclusion:** although they have similar correlation coefficients, distributions differ between both sets.

# %% [markdown]
# #### Parch vs SibSp

# %%
plot_bivariate_scatter(train_df, "Parch", "SibSp", x_jitter=0.14, y_jitter=0.14)

# %%
plot_train_test_boxplot(train_df, test_df, "SibSp", "Parch")

# %%
print("PCC for the train set: ", corr_value(corr_train, "Parch", "SibSp"))
print("PCC for the test set: ", corr_value(corr_test, "Parch", "SibSp"))

# %% [markdown]
# **Conclusion:** distributions look quite the same with strong correlation coefficients, we will combine them later.

# %% [markdown]
# ### 3.6 Exploring categorical features
#
# ### Univariate analysis
#
# Let's first analyze features individually.
#
# #### Embarked

# %%
# Embarked feature vs Survived
plot_survival_rate(train_df, "Embarked", order=["S", "C", "Q"], labels=EMBARKED_LABELS)

# %% [markdown]
# It's curious how an embarkment has an influence on `Survival`, this must be related to another feature and we'll dive in with bivariate analysis.

# %%
# Train set vs Test set
plot_categorical_split(train_df, test_df, "Embarked", order=["S", "C", "Q"], labels=EMBARKED_LABELS)

# %% [markdown]
# Quite similar distributions between the train set and the test set as we can see.
#
# **Conclusion:** we can use `Embarked` as is or mix it with other features.

# %% [markdown]
# #### Sex
# Everyone watched *Titanic*, we all know that women were more likely to survive this disaster.

# %%
# Sex feature vs Survived
plot_survival_rate(train_df, "Sex", order=["male", "female"], labels=SEX_LABELS)

# %%
# Train set vs Test set
plot_categorical_split(train_df, test_df, "Sex", order=["male", "female"], labels=SEX_LABELS)

# %% [markdown]
# Quite similar distributions between the train set and the test set as we can see.
#
# **Conclusion:** we can use `Sex` as is or mix it with other features.

# %% [markdown]
# #### Pclass

# %%
# Pclass feature vs Survived
plot_survival_rate(train_df, "Pclass", order=[1, 2, 3], labels=PCLASS_LABELS)

# %% [markdown]
# Wealthier passengers had more influence on the Titanic, it appears that they were more likely to find a place on a lifeboat.

# %%
# Train set vs Test set
plot_categorical_split(train_df, test_df, "Pclass", order=[1, 2, 3], labels=PCLASS_LABELS)

# %% [markdown]
# Quite similar distributions between the train set and the test set as we can see.
#
# **Conclusion:** we can use `Pclass` as is or mix it with other features.

# %% [markdown]
# ### Bivariate analysis
# Let's then see if there is an impact of a feature on another.
#
# #### Continuous and categorical variables
#
# When dealing with continuous and categorical variables, we can look at statistical significance through one-way variance analysis (**ANOVA**).
#
# If we denote by $k_{g,i}$ the $i$-th observation of the continuous variable in group $g$, $n_g$ the number of observations in group $g$, $T$ the grand sum of the continuous variable across all $N = \sum_g n_g$ observations, we can define $SS_{\text{between}}$ the *Sum of Squares Between*:
#
# $$SS_{\text{between}} = \sum_{g} \frac{\left(\sum_{i=1}^{n_g} k_{g,i}\right)^2}{n_g} - \frac{T^2}{N}$$
#
# If we denote by $Y$ a value of the continuous variable ; we can define $SS_{\text{total}}$ the *Sum of Squares Total*:
#
# $$SS_{\text{total}} = \sum Y^2 - \frac{T^2}{N}$$
#
# We then have access to the *effect size* $\eta^2$ which tells us the proportion of variance explained by the categorical group:
#
# $$\eta^2 = \frac{SS_{\text{between}}}{SS_{\text{total}}}$$
#
# For the value of $\eta^2$, we refer to *Cohen's (1988) $\eta^2$* benchmarks:
# * Small effect: 0.01
# * Medium effect: 0.059
# * Large effect: 0.138

# %%
import statsmodels.api as sm
from statsmodels.formula.api import ols


def compute_anova(dataset: pl.DataFrame, group: str, weight: str) -> float:
    """Compute one-way ANOVA effect size (eta-squared).

    :param dataset: Polars DataFrame
    :param group: categorical feature name
    :param weight: continuous feature name
    :return: eta-squared effect size
    """
    valid = dataset.select(group, weight).drop_nulls().to_dict(as_series=False)
    mod = ols(f"{weight} ~ C({group})", data=valid).fit()
    aov_table = sm.stats.anova_lm(mod, typ=2)
    return float(
        aov_table["sum_sq"].iloc[0] / (aov_table["sum_sq"].iloc[0] + aov_table["sum_sq"].iloc[1])
    )


# %% [markdown]
# #### Categorical and discrete variables
# When dealing with two categorical or discrete variables, we can test statistical independence through Pearson's $\chi^2$ contingency test.
#
# In its general statement, if there are $r$ rows and $c$ columns in the contingency table, the *expected frequency* for cell $(i, j)$ under independence is:
#
# $$E_{{i,j}}=Np_{{i\cdot }}p_{{\cdot j}}$$
#
# where $N$ is the total sample size, and:
#
# $$p_{{i\cdot }}={\frac  {O_{{i\cdot }}}{N}}=\sum _{{j=1}}^{c}{\frac  {O_{{i,j}}}{N}}$$
#
# is the fraction of observations of type $i$ ignoring the column attribute, and:
#
# $${\displaystyle p_{\cdot j}={\frac {O_{\cdot j}}{N}}=\sum _{i=1}^{r}{\frac {O_{i,j}}{N}}}$$
#
# is the fraction of observations of type $j$ ignoring the row attribute. The term *frequencies* refers to absolute counts rather than normalized proportions.
#
# The value of the test-statistic is:
#
# $$\chi ^{2}=\sum _{{i=1}}^{{r}}\sum _{{j=1}}^{{c}}{(O_{{i,j}}-E_{{i,j}})^{2} \over E_{{i,j}}} = N\sum _{{i,j}}p_{{i\cdot }}p_{{\cdot j}}\left({\frac  {(O_{{i,j}}/N)-p_{{i\cdot }}p_{{\cdot j}}}{p_{{i\cdot }}p_{{\cdot j}}}}\right)^{2}$$
#
# The null hypothesis $H_0$ is that the two variables are independent ($H_0$ rejected if $p \leq 0.05$). Note that for `Parch` and `SibSp`, rare large-family counts ($\ge 3$) yield expected cell counts $< 5$, so asymptotic $\chi^2$ $p$-values on those tables are approximate.

# %%
from scipy.stats import chi2_contingency


def chisq(dataset: pl.DataFrame, c1: str, c2: str) -> None:
    """Perform the Chi-squared independence test.

    :param dataset: Polars DataFrame
    :param c1: feature 1
    :param c2: feature 2
    """
    valid = dataset.select(c1, c2).drop_nulls()
    rows = sorted(valid[c2].unique().to_list())
    cols = sorted(valid[c1].unique().to_list())
    counts = {
        (row[0], row[1]): int(row[2])
        for row in valid.group_by(c2, c1).len().select(c2, c1, "len").iter_rows()
    }
    ctsum = np.array([[counts.get((r, c), 0) for c in cols] for r in rows], dtype=int)
    result = chi2_contingency(ctsum)

    print("Chi^2:", result.statistic)
    print("p-value:", result.pvalue)
    print("Degrees of freedom:", result.dof)


# %% [markdown]
# #### Embarked vs Age

# %%
plot_train_test_boxplot(
    train_df, test_df, "Embarked", "Age", order=["S", "C", "Q"], labels=EMBARKED_LABELS
)

# %%
train_esq_sm = compute_anova(train_df, "Embarked", "Age")
test_esq_sm = compute_anova(test_df, "Embarked", "Age")

print("ANOVA 1-way for the train set: ", train_esq_sm)
print("ANOVA 1-way for the test set: ", test_esq_sm)

# %% [markdown]
# For the **train set**, the effect of `Embarked` on `Age` is **low** (0.0018).
#
# For the **test set**, the effect of `Embarked` on `Age` is **low/medium** (0.0327).
#
# **Conclusion:** the effect of `Embarked` on `Age` differs by about **3.1%** between the two sets.

# %% [markdown]
# #### Embarked vs Fare

# %%
plot_train_test_boxplot(
    train_df, test_df, "Embarked", "Fare", order=["S", "C", "Q"], labels=EMBARKED_LABELS
)

# %%
train_esq_sm = compute_anova(train_df, "Embarked", "Fare")
test_esq_sm = compute_anova(test_df, "Embarked", "Fare")

print("ANOVA 1-way for the train set: ", train_esq_sm)
print("ANOVA 1-way for the test set: ", test_esq_sm)


# %% [markdown]
# For the **train set**, the effect of `Embarked` on `Fare` is **medium/high** (0.0793).
#
# For the **test set**, the effect of `Embarked` on `Fare` is **medium/high** (0.1065).
#
# **Conclusion:** the effect of `Embarked` on `Fare` differs by about **2.7%** between the two sets.

# %% [markdown]
# #### Embarked vs Parch
# Let's first write a quick function to plot the proportion of `Embarked` by another discrete variable.

# %%
def plot_embarked_variable(dataset: pl.DataFrame, variable: str, *, split: str = "") -> None:
    """Plot the proportion of Embarked values within each value of variable.

    :param dataset: Polars DataFrame
    :param variable: discrete variable on the x-axis
    :param split: optional split label for the chart title
    """
    plot_stacked_proportion(
        dataset,
        variable,
        "Embarked",
        ["S", "C", "Q"],
        EMBARKED_PALETTE,
        category_labels=EMBARKED_LABELS,
        split=split,
    )


# %% [markdown]
# Train set:

# %%
plot_embarked_variable(train_df, "Parch", split="Train Set")
chisq(train_df, "Embarked", "Parch")

# %% [markdown]
# Test set:

# %%
plot_embarked_variable(test_df, "Parch", split="Test Set")
chisq(test_df, "Embarked", "Parch")

# %% [markdown]
# **Conclusion:** It is worth noticing that `Embarked` and `Parch` **are not** considered independent on the test set but they **are** on the train set.

# %% [markdown]
# #### Embarked vs SibSp
# Train set:

# %%
plot_embarked_variable(train_df, "SibSp", split="Train Set")
chisq(train_df, "Embarked", "SibSp")

# %% [markdown]
# Test set:

# %%
plot_embarked_variable(test_df, "SibSp", split="Test Set")
chisq(test_df, "Embarked", "SibSp")

# %% [markdown]
# **Conclusion:** `Embarked` and `SibSp` are not considered independent on the train set but they are on the test set.

# %% [markdown]
# #### Embarked vs Sex
# Train set:

# %%
plot_embarked_variable(train_df, "Sex", split="Train Set")
chisq(train_df, "Embarked", "Sex")

# %% [markdown]
# Test set:

# %%
plot_embarked_variable(test_df, "Sex", split="Test Set")
chisq(test_df, "Embarked", "Sex")

# %% [markdown]
# It appears that on both sets, the proportion of male is higher from Southampton (S), thus influencing `Survival`.
#
# **Conclusion:** `Embarked` and `Sex` **are not** considered independent both on the train set and test set.

# %% [markdown]
# #### Embarked vs Pclass
# Train set:

# %%
plot_embarked_variable(train_df, "Pclass", split="Train Set")
chisq(train_df, "Embarked", "Pclass")

# %% [markdown]
# Test set:

# %%
plot_embarked_variable(test_df, "Pclass", split="Test Set")
chisq(test_df, "Embarked", "Pclass")

# %% [markdown]
# It appears that the proportion of wealthy people is higher from Cherbourg (C), thus influencing `Survival`.
#
# **Conclusion:** `Embarked` and `Pclass` are considered **strongly dependent** both on the train set and test set.

# %% [markdown]
# #### Sex vs Age

# %%
plot_train_test_boxplot(
    train_df, test_df, "Sex", "Age", order=["male", "female"], labels=SEX_LABELS
)

# %%
train_esq_sm = compute_anova(train_df, "Sex", "Age")
test_esq_sm = compute_anova(test_df, "Sex", "Age")

print("ANOVA 1-way for the train set: ", train_esq_sm)
print("ANOVA 1-way for the test set: ", test_esq_sm)

# %% [markdown]
# For the **train set**, the effect of `Sex` on `Age` is **low** (0.0087).
#
# For the **test set**, the effect of `Sex` on `Age` is **low** (1.6084e-10).
#
# **Conclusion:** the effect of `Sex` on `Age` differs by less than **1%** between the two sets.

# %% [markdown]
# #### Sex vs Fare

# %%
plot_train_test_boxplot(
    train_df, test_df, "Sex", "Fare", order=["male", "female"], labels=SEX_LABELS
)

# %%
train_esq_sm = compute_anova(train_df, "Sex", "Fare")
test_esq_sm = compute_anova(test_df, "Sex", "Fare")

print("ANOVA 1-way for the train set: ", train_esq_sm)
print("ANOVA 1-way for the test set: ", test_esq_sm)


# %% [markdown]
# For the **train set**, the effect of `Sex` on `Fare` is **low/medium** (0.0332).
#
# For the **test set**, the effect of `Sex` on `Fare` is **low/medium** (0.0367).
#
# **Conclusion:** the effect of `Sex` on `Fare` differs for less than **1%** between the two sets.

# %% [markdown]
# #### Sex vs Parch
# Let's first write a quick function to plot the proportion of `Sex` by another discrete variable.

# %%
def plot_sex_variable(dataset: pl.DataFrame, variable: str, *, split: str = "") -> None:
    """Plot the proportion of Sex values within each value of variable.

    :param dataset: Polars DataFrame
    :param variable: discrete variable on the x-axis
    :param split: optional split label for the chart title
    """
    plot_stacked_proportion(
        dataset,
        variable,
        "Sex",
        ["male", "female"],
        SEX_PALETTE,
        category_labels=SEX_LABELS,
        split=split,
    )


# %% [markdown]
# Train set:

# %%
plot_sex_variable(train_df, "Parch", split="Train Set")
chisq(train_df, "Sex", "Parch")

# %% [markdown]
# Test set:

# %%
plot_sex_variable(test_df, "Parch", split="Test Set")
chisq(test_df, "Sex", "Parch")

# %% [markdown]
# **Conclusion:** `Sex` and `Parch` are considered **strongly dependent** both on the train set and test set.

# %% [markdown]
# #### Sex vs SibSp
# Train set:

# %%
plot_sex_variable(train_df, "SibSp", split="Train Set")
chisq(train_df, "Sex", "SibSp")

# %% [markdown]
# Test set:

# %%
plot_sex_variable(test_df, "SibSp", split="Test Set")
chisq(test_df, "Sex", "SibSp")

# %% [markdown]
# **Conclusion:** `Sex` and `SibSp` are considered **strongly dependent** both on the train set and test set.

# %% [markdown]
# #### Sex vs Pclass
# Train set:

# %%
plot_sex_variable(train_df, "Pclass", split="Train Set")
chisq(train_df, "Sex", "Pclass")

# %% [markdown]
# Test set:

# %%
plot_sex_variable(test_df, "Pclass", split="Test Set")
chisq(test_df, "Sex", "Pclass")

# %% [markdown]
# **Conclusion:** `Sex` and `Pclass` are considered **strongly dependent** both on the train set and test set.

# %% [markdown]
# #### Pclass vs Age

# %%
plot_train_test_boxplot(train_df, test_df, "Pclass", "Age", order=[1, 2, 3], labels=PCLASS_LABELS)

# %%
train_esq_sm = compute_anova(train_df, "Pclass", "Age")
test_esq_sm = compute_anova(test_df, "Pclass", "Age")

print("ANOVA 1-way for the train set: ", train_esq_sm)
print("ANOVA 1-way for the test set: ", test_esq_sm)

# %% [markdown]
# For the **train set**, the effect of `Pclass` on `Age` is **high** (0.1391).
#
# For the **test set**, the effect of `Pclass` on `Age` is **high** (0.2553).
#
# **Conclusion:** the effect of `Pclass` on `Age` differs by about **11.6%** between the two sets.

# %% [markdown]
# #### Pclass vs Fare

# %%
plot_train_test_boxplot(train_df, test_df, "Pclass", "Fare", order=[1, 2, 3], labels=PCLASS_LABELS)

# %%
train_esq_sm = compute_anova(train_df, "Pclass", "Fare")
test_esq_sm = compute_anova(test_df, "Pclass", "Fare")

print("ANOVA 1-way for the train set: ", train_esq_sm)
print("ANOVA 1-way for the test set: ", test_esq_sm)


# %% [markdown]
# For the **train set**, the effect of `Pclass` on `Fare` is **high** (0.3531).
#
# For the **test set**, the effect of `Pclass` on `Fare` is **high** (0.3856).
#
# **Conclusion:** the effect of `Pclass` on `Fare` differs by about **3.2%** between the two sets.

# %% [markdown]
# #### Pclass vs Parch
# Let's first write a quick function to plot the proportion of `Pclass` by another discrete variable.

# %%
def plot_pclass_variable(dataset: pl.DataFrame, variable: str, *, split: str = "") -> None:
    """Plot the proportion of Pclass values within each value of variable.

    :param dataset: Polars DataFrame
    :param variable: discrete variable on the x-axis
    :param split: optional split label for the chart title
    """
    plot_stacked_proportion(
        dataset,
        variable,
        "Pclass",
        [1, 2, 3],
        PCLASS_PALETTE,
        category_labels=PCLASS_LABELS,
        split=split,
    )


# %% [markdown]
# Train set:

# %%
plot_pclass_variable(train_df, "Parch", split="Train Set")
chisq(train_df, "Pclass", "Parch")

# %% [markdown]
# Test set:

# %%
plot_pclass_variable(test_df, "Parch", split="Test Set")
chisq(test_df, "Pclass", "Parch")

# %% [markdown]
# Even though `Parch == 3` looks noisy across the two splits (only 5 train and 3 test passengers), the overall contingency tables do not reject independence ($p = 0.38$ on train, $p = 0.52$ on test).
#
# **Conclusion:** `Pclass` and `Parch` **are not** statistically dependent at $\alpha = 0.05$ on either set.

# %% [markdown]
# #### Pclass vs SibSp
# Train set:

# %%
plot_pclass_variable(train_df, "SibSp", split="Train Set")
chisq(train_df, "Pclass", "SibSp")

# %% [markdown]
# Test set:

# %%
plot_pclass_variable(test_df, "SibSp", split="Test Set")
chisq(test_df, "Pclass", "SibSp")

# %% [markdown]
# **Conclusion:** `Pclass` and `SibSp` **are** statistically dependent on both the train set ($p \approx 9.9 \times 10^{-7}$) and the test set ($p \approx 0.031$), largely driven by large families (`SibSp >= 3`) traveling predominantly in 3rd class.

# %% [markdown]
# ## Step 4: Preparing the data for consumption <a id="step4"></a>
# We will proceed with **outliers elimination** and **leakage-free feature engineering** (all imputation statistics, quantile cutoffs, and category vocabularies are fitted strictly on `train_df` and applied to `test_df`).
# ### 4.1 Outliers elimination
# Outliers can hurt model generalization; let's drop a 1% ratio on `train_df` with the **Isolation Forest** algorithm on `Age`, `Fare`, `Parch`, `SibSp`. For details on the algorithm, see the original paper: https://doi.org/10.1109/ICDM.2008.17.

# %%
outlier_features = ["Age", "Fare", "Parch", "SibSp"]
X_train = train_df.select("PassengerId", *outlier_features).drop_nulls()

std_scaler = StandardScaler()
X_scaled = std_scaler.fit_transform(X_train.select(outlier_features))

clf = ensemble.IsolationForest(contamination=0.01, random_state=0)
y_pred = clf.fit_predict(X_scaled)

X_train = X_train.with_columns(pl.Series("isOutlier", y_pred))

outliers_df = X_train.filter(pl.col("isOutlier") == -1)
train_df = train_df.join(outliers_df.select("PassengerId"), on="PassengerId", how="anti")

# %% [markdown]
# #### Deleted outliers (1% ratio)

# %%
outliers_df

# %% [markdown]
# ### 4.2. Feature engineering
# Let's now create and transform features using statistics fitted strictly on `train_df` so no test-set information leaks into training.
# ### Sex
# #### Mapping Sex
# Map `Sex` to a binary indicator (`0` = male, `1` = female).

# %%
def encode_dummies(
    dataset: pl.DataFrame,
    column: str,
    *,
    prefix: str | None = None,
    drop_first: bool = True,
) -> pl.DataFrame:
    """One-hot encode a column into sorted boolean indicators with optional drop_first."""
    col_prefix = prefix or column
    categories = sorted(dataset[column].drop_nulls().unique().to_list())
    kept = categories[1:] if drop_first else categories
    return dataset.with_columns(
        [pl.col(column).eq_missing(cat).alias(f"{col_prefix}_{cat}") for cat in kept]
    ).drop(column)


def quantile_breaks(dataset: pl.DataFrame, column: str, n_bins: int) -> list[float]:
    """Compute interior linear-quantile breakpoints for n_bins equal-frequency bins."""
    quantiles = [i / n_bins for i in range(1, n_bins)]
    return [
        float(val)
        for val in dataset.select(
            [
                pl.col(column).quantile(q, interpolation="linear").alias(f"q{i}")
                for i, q in enumerate(quantiles)
            ]
        ).row(0)
    ]


def align_columns(
    dataset: pl.DataFrame,
    columns: Sequence[str],
    *,
    fill_value: bool = False,
) -> pl.DataFrame:
    """Align a DataFrame's columns to a reference order, filling missing columns."""
    missing = [pl.lit(fill_value).alias(col) for col in columns if col not in dataset.columns]
    if missing:
        dataset = dataset.with_columns(missing)
    return dataset.select(columns)


sex_map = {"male": 0, "female": 1}
train_df = train_df.with_columns(pl.col("Sex").replace_strict(sex_map, return_dtype=pl.Int64))
test_df = test_df.with_columns(pl.col("Sex").replace_strict(sex_map, return_dtype=pl.Int64))

# %% [markdown]
# ### Fare
# #### Imputing Fare
# There is 1 missing `Fare` value in `test_df`; fill missing values using the **training** median.

# %%
fare_median = float(train_df.select(pl.col("Fare").median()).item())
train_df = train_df.with_columns(pl.col("Fare").fill_null(fare_median))
test_df = test_df.with_columns(pl.col("Fare").fill_null(fare_median))

# %% [markdown]
# #### Reducing Fare skewness

# %%
# Apply log transform to positive Fare values to reduce right skewness
log_fare_expr = pl.when(pl.col("Fare") > 0).then(pl.col("Fare").log()).otherwise(0.0).alias("Fare")
train_df = train_df.with_columns(log_fare_expr)
test_df = test_df.with_columns(log_fare_expr)

_, ax = plt.subplots(figsize=(11, 4.0), constrained_layout=True)
sns.histplot(
    train_df["Fare"],
    ax=ax,
    bins=30,
    kde=True,
    stat="density",
    color=COLORS["train"],
    alpha=0.35,
    edgecolor="#FFFFFF",
    linewidth=0.7,
    line_kws={"linewidth": 2.2, "color": COLORS["train"]},
)
log_fare_med_raw, log_fare_skew_raw = train_df.select(
    median=pl.col("Fare").median(),
    skew=pl.col("Fare").skew(bias=False),
).row(0)
log_fare_med = float(log_fare_med_raw)
log_fare_skew = float(log_fare_skew_raw)
ax.axvline(log_fare_med, color=COLORS["train"], linestyle="--", linewidth=1.2, alpha=0.9)
ax.text(
    0.98,
    0.92,
    f"Skewness = {log_fare_skew:.2f}\nMedian = {log_fare_med:.2f}",
    transform=ax.transAxes,
    ha="right",
    va="top",
    fontsize=9.5,
    fontweight="medium",
    color=COLORS["ink"],
    bbox={
        "boxstyle": "round,pad=0.4",
        "facecolor": COLORS["surface"],
        "edgecolor": COLORS["grid"],
        "linewidth": 0.9,
    },
)
ax.set_xlabel("log(Fare)")
ax.set_ylabel("Density")
ax.set_title("Log-Transformed Fare Distribution (Train Set)", loc="left")
style_ax(ax, grid_axis="y")

# %% [markdown]
# #### Making Fare bins
# Fit 6 quantile bin edges on `train_df["Fare"]` and apply the same cutoffs to `test_df`.

# %%
fare_breaks = quantile_breaks(train_df, "Fare", n_bins=6)
fare_bin_expr = (
    pl.col("Fare")
    .bin_intervals(fare_breaks, labels=False, right_closed=True)
    .cast(pl.Int64)
    .alias("FareBin_Code")
)

train_df = train_df.with_columns(fare_bin_expr).drop("Fare")
test_df = test_df.with_columns(fare_bin_expr).drop("Fare")

# %% [markdown]
# Let's verify whether log-transforming and quantile-binning `Fare` reduced the train-test divergence.

# %%
logfare_jsd = JSD(
    train_df["FareBin_Code"].to_numpy(),
    test_df["FareBin_Code"].to_numpy(),
    discrete=True,
)
print("Jensen-Shannon divergence of FareBin_Code:", np.mean(logfare_jsd))
print("Standard deviation:", np.std(logfare_jsd))

# %%
plot_jsd_comparison(
    {"Raw Fare": fare_jsd, "FareBin_Code": logfare_jsd},
    title="Bootstrap Jensen-Shannon Divergence: Raw Fare vs. Binned LogFare",
)

# %% [markdown]
# Great: binning log-transformed `Fare` **cuts train-test JSD by roughly an order of magnitude** (`~0.033` down to `~0.004` nats), making it a much more consistent feature across splits.

# %% [markdown]
# ### Ticket
# #### Extracting and normalizing the prefix
# Ticket numbers may carry an alphanumeric prefix tied to booking office or class. Strip punctuation (`.` and `/`) and normalize case before one-hot encoding.

# %%
def ticket_prefix_expr(column: str = "Ticket") -> pl.Expr:
    return (
        pl.when(pl.col(column).str.contains(r"^\d+$"))
        .then(pl.lit("X"))
        .otherwise(
            pl.col(column)
            .str.replace_all(r"[./]", "")
            .str.strip_chars()
            .str.split(" ")
            .list.first()
            .str.to_uppercase()
        )
        .alias(column)
    )


train_df = train_df.with_columns(ticket_prefix_expr())
test_df = test_df.with_columns(ticket_prefix_expr())

# %% [markdown]
# #### Getting Ticket dummy variables

# %%
train_df = encode_dummies(train_df, "Ticket", drop_first=True)
test_df = encode_dummies(test_df, "Ticket", drop_first=True)

# %% [markdown]
# ### Title
# #### Creating Title
# Extract passenger honorifics from `Name`, normalize French/equivalent forms (`Mlle`, `Ms` -> `Miss`; `Mme` -> `Mrs`), and group titles occurring fewer than 10 times in `train_df` (plus any unseen test titles) into `Rare`.

# %%
def title_expr(column: str = "Name") -> pl.Expr:
    return (
        pl.col(column)
        .str.split(",")
        .list.get(1)
        .str.split(".")
        .list.first()
        .str.strip_chars()
        .replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
        .alias("Title")
    )


train_df = train_df.with_columns(title_expr())
test_df = test_df.with_columns(title_expr())

frequent_titles = train_df["Title"].value_counts().filter(pl.col("count") >= 10)["Title"].to_list()
title_codes = {"Mr": 0, "Miss": 1, "Mrs": 2, "Master": 3, "Rare": 4}
frequent_title_codes = {
    title: title_codes[title] for title in frequent_titles if title in title_codes
}
title_code_expr = (
    pl.col("Title")
    .replace_strict(frequent_title_codes, default=title_codes["Rare"], return_dtype=pl.Int64)
    .alias("Title")
)

train_df = train_df.with_columns(title_code_expr)
test_df = test_df.with_columns(title_code_expr)

# %% [markdown]
# #### Getting Title dummy variables
# `Title` is nominal rather than ordinal, so let's create `k - 1` dummy variables out of it.

# %%
train_df = encode_dummies(train_df, "Title", drop_first=True)
test_df = encode_dummies(test_df, "Title", drop_first=True)

# %% [markdown]
# ### Family_Size
# #### Creating Family_Size
# Combine `Parch` and `SibSp` into total aboard family size: `Family_Size = Parch + SibSp + 1`.

# %%
family_size_expr = (pl.col("Parch") + pl.col("SibSp") + 1).alias("Family_Size")
train_df = train_df.with_columns(family_size_expr)
test_df = test_df.with_columns(family_size_expr)

# %%
fs_jsd = JSD(
    train_df["Family_Size"].to_numpy(),
    test_df["Family_Size"].to_numpy(),
    discrete=True,
)
print("Jensen-Shannon divergence of Family_Size:", np.mean(fs_jsd))
print("Standard deviation:", np.std(fs_jsd))

# %%
plot_jsd_comparison(
    {"Parch": parch_jsd, "SibSp": sibsp_jsd, "Family_Size": fs_jsd},
    title="Bootstrap Jensen-Shannon Divergence: Parch, SibSp, and Family_Size",
)

# %% [markdown]
# Combining correlated `Parch` and `SibSp` into `Family_Size` preserves their low train-test divergence (`~0.006` nats) while reducing feature dimensionality.

# %% [markdown]
# ### Remaining missing values
# Let's check which columns still contain missing values (`Age`, `Cabin`, and 2 `Embarked` rows in `train_df`):

# %%
print("Train dataset missing columns:")
train_nulls = train_df.null_count()
train_nulls.select(col for col in train_nulls.columns if train_nulls[col].item() > 0)

# %%
print("Test dataset missing columns:")
test_nulls = test_df.null_count()
test_nulls.select(col for col in test_nulls.columns if test_nulls[col].item() > 0)

# %% [markdown]
# #### Dropping Name, Parch, SibSp
# Let's drop the raw columns superseded by engineered features:
# * `Name`: used to create `Title`
# * `Parch`: used to create `Family_Size`
# * `SibSp`: used to create `Family_Size`

# %%
train_df = train_df.drop("Name", "Parch", "SibSp")
test_df = test_df.drop("Name", "Parch", "SibSp")

# %% [markdown]
# ### Embarked
# #### Filling Embarked
# Fill missing `Embarked` values using the training mode (`"S"`).

# %%
embarked_mode = train_df["Embarked"].drop_nulls().mode().item(0)
train_df = train_df.with_columns(pl.col("Embarked").fill_null(embarked_mode))
test_df = test_df.with_columns(pl.col("Embarked").fill_null(embarked_mode))

# %% [markdown]
# #### Getting Embarked dummy variables

# %%
train_df = encode_dummies(train_df, "Embarked", drop_first=True)
test_df = encode_dummies(test_df, "Embarked", drop_first=True)

# %% [markdown]
# ### Deck
# #### Creating Deck
# Many `Cabin` entries are missing (especially in 3rd class). Fill missing values with `"X"` and extract the leading deck letter, then inspect survival by deck on `train_df`.

# %%
cabin_deck_expr = pl.col("Cabin").fill_null("X").str.slice(0, 1).alias("Cabin")
train_df = train_df.with_columns(cabin_deck_expr)
test_df = test_df.with_columns(cabin_deck_expr)

# %%
cabin_order = ["A", "B", "C", "D", "E", "F", "G", "T", "X"]
plot_survival_rate(
    train_df,
    "Cabin",
    order=cabin_order,
    labels={"X": "X (None)"},
    title="Survival Rate by Cabin Deck",
)

# %% [markdown]
# #### Getting Deck dummy variables

# %%
train_df = encode_dummies(train_df, "Cabin", prefix="Deck", drop_first=True)
test_df = encode_dummies(test_df, "Cabin", prefix="Deck", drop_first=True)

# Align test_df dummy columns to train_df features (keeping PassengerId, excluding Survived)
feature_cols_with_age = [c for c in train_df.columns if c not in ("PassengerId", "Survived")]
test_df = align_columns(test_df, ["PassengerId", *feature_cols_with_age], fill_value=False)

# %% [markdown]
# ### Age
# #### Imputing Age with MICE (`IterativeImputer`)
# Rather than collapsing ~20% missing `Age` values onto a single median constant, we predict missing ages conditionally from `Pclass`, `Sex`, `FareBin_Code`, `Family_Size`, and the one-hot `Title` indicators using scikit-learn's MICE implementation (`IterativeImputer`, formerly experimental `MICEImputer`), fitted strictly on `train_df`. For example, young boys titled `"Master"` with missing ages are imputed around `0.4-4.7` years rather than `28.0`.

# %%
mice_cols = [
    "Age",
    "Pclass",
    "Sex",
    "FareBin_Code",
    "Family_Size",
    "Title_1",
    "Title_2",
    "Title_3",
    "Title_4",
]
mice_imputer = IterativeImputer(random_state=0, max_iter=20)
train_age = np.clip(mice_imputer.fit_transform(train_df.select(mice_cols))[:, 0], 0.42, 80.0)
test_age = np.clip(mice_imputer.transform(test_df.select(mice_cols))[:, 0], 0.42, 80.0)
train_df = train_df.with_columns(pl.Series("Age", train_age))
test_df = test_df.with_columns(pl.Series("Age", test_age))

# %% [markdown]
# #### Making Age bins
# Fit 5 balanced quintile bin cutoffs (`~[0.42, 19, 26, 30, 40, 80]`) on `train_df["Age"]` and apply them to `test_df`.

# %%
age_breaks = quantile_breaks(train_df, "Age", n_bins=5)
age_bin_expr = (
    pl.col("Age")
    .bin_intervals(age_breaks, labels=False, right_closed=True)
    .cast(pl.Int64)
    .alias("AgeBin_Code")
)

train_df = train_df.with_columns(age_bin_expr).drop("Age")
test_df = test_df.with_columns(age_bin_expr).drop("Age")

# %% [markdown]
# Let's compare `Sex`, `Pclass`, and `AgeBin_Code` by `Survived` on `train_df`.

# %%
# Stacked discrete comparison of Sex, Pclass, and AgeBin_Code by Survival
age_bin_order = [0, 1, 2, 3, 4]
sex_rows = [(0, "Male"), (1, "Female")]
pclass_cols = [(1, "1st Class"), (2, "2nd Class"), (3, "3rd Class")]

grid_counts = {
    (int(sex), int(pclass), int(surv), int(age_bin)): int(cnt)
    for sex, pclass, surv, age_bin, cnt in train_df.group_by(
        "Sex", "Pclass", "Survived", "AgeBin_Code"
    )
    .len()
    .select("Sex", "Pclass", "Survived", "AgeBin_Code", "len")
    .iter_rows()
}

fig, axes = plt.subplots(
    2, 3, figsize=(11.5, 6.2), sharex=True, sharey=True, constrained_layout=True
)
for row_idx, (sex_val, sex_name) in enumerate(sex_rows):
    for col_idx, (pclass_val, pclass_name) in enumerate(pclass_cols):
        ax = axes[row_idx, col_idx]
        perished = np.array(
            [grid_counts.get((sex_val, pclass_val, 0, b), 0) for b in age_bin_order], dtype=int
        )
        survived = np.array(
            [grid_counts.get((sex_val, pclass_val, 1, b), 0) for b in age_bin_order], dtype=int
        )
        panel_total = int(perished.sum() + survived.sum())
        ax.bar(
            age_bin_order,
            perished,
            width=0.66,
            color=COLORS["perished"],
            edgecolor="#FFFFFF",
            linewidth=0.8,
            label=SURVIVAL_LABELS[0],
        )
        ax.bar(
            age_bin_order,
            survived,
            bottom=perished,
            width=0.66,
            color=COLORS["survived"],
            edgecolor="#FFFFFF",
            linewidth=0.8,
            label=SURVIVAL_LABELS[1],
        )
        ax.set_xticks(age_bin_order)
        ax.set_title(f"{sex_name} | {pclass_name} (n = {panel_total:,})", loc="left", fontsize=10.5)
        if row_idx == 1:
            ax.set_xlabel("Age quintile (AgeBin_Code)")
        if col_idx == 0:
            ax.set_ylabel("Passengers")
        style_ax(ax, grid_axis="y")

fig.legend(
    handles=[
        Patch(facecolor=COLORS["perished"], label=SURVIVAL_LABELS[0]),
        Patch(facecolor=COLORS["survived"], label=SURVIVAL_LABELS[1]),
    ],
    loc="upper right",
    bbox_to_anchor=(0.99, 1.01),
    ncol=2,
    frameon=False,
    handlelength=1.1,
)
fig.suptitle("Passenger Survival by Sex, Class, and Age Quintile", x=0.01, ha="left")

# %% [markdown]
# ### A glance at our dataset

# %%
train_df = train_df.with_columns(pl.col("Survived").cast(pl.Int64))
train_df.sample(5, seed=0)

# %% [markdown]
# ### 4.3. Data formatting
#
# Separate `X`, `y`, and aligned `X_test`. Feature standardization (`StandardScaler`) is placed inside each scikit-learn `Pipeline` in Step 5 so validation folds never leak mean/variance into training folds.

# %%
X = train_df.drop("PassengerId", "Survived")
y = train_df["Survived"]
X_test = align_columns(test_df, X.columns, fill_value=False)
test_passenger_ids = test_df["PassengerId"]

# %% [markdown]
# ## Step 5: Modeling the data <a id="step5"></a>
# ### 5.1. Model performance with Stratified Cross-Validation (CV)
# Compare baseline classification pipelines (`StandardScaler` + classifier) from `scikit-learn`, `xgboost`, `lightgbm`, and `catboost` across 10 stratified 70/30 splits (`StratifiedShuffleSplit`).

# %%
def make_scaled_pipeline(estimator):
    return Pipeline([("scaler", StandardScaler()), ("clf", estimator)])


MLA = [
    ensemble.RandomForestClassifier(random_state=0),
    neighbors.KNeighborsClassifier(),
    XGBClassifier(random_state=0, eval_metric="logloss"),
    lgb.LGBMClassifier(verbosity=-1, random_state=0),
    CatBoostClassifier(
        iterations=100, logging_level="Silent", random_seed=0, allow_writing_files=False
    ),
]

cv_split = model_selection.StratifiedShuffleSplit(
    n_splits=10, test_size=0.3, train_size=0.7, random_state=0
)

mla_rows = []
for alg in MLA:
    mla_name = alg.__class__.__name__
    pipe = make_scaled_pipeline(alg)
    cv_results = model_selection.cross_validate(pipe, X, y, cv=cv_split, return_train_score=True)

    mla_rows.append(
        {
            "MLA Name": mla_name,
            "MLA Parameters": str(alg.get_params()),
            "MLA Train Accuracy Mean": cv_results["train_score"].mean(),
            "MLA Test Accuracy Mean": cv_results["test_score"].mean(),
            "MLA Test Accuracy 3*STD": cv_results["test_score"].std() * 3,
            "MLA Time": cv_results["fit_time"].mean(),
        }
    )

MLA_compare = pl.DataFrame(mla_rows).sort("MLA Test Accuracy Mean", descending=True)
MLA_compare

# %%
_, ax = plt.subplots(figsize=(10.5, 4.4), constrained_layout=True)

means = MLA_compare["MLA Test Accuracy Mean"].cast(pl.Float64).to_numpy()
stds = MLA_compare["MLA Test Accuracy 3*STD"].cast(pl.Float64).to_numpy() / 3.0
names = MLA_compare["MLA Name"].to_list()
y_pos = np.arange(len(names))
bar_colors = [COLORS["train"] if idx == 0 else COLORS["perished"] for idx in range(len(names))]

ax.barh(
    y_pos,
    means,
    xerr=stds,
    height=0.56,
    color=bar_colors,
    alpha=0.9,
    edgecolor="#FFFFFF",
    linewidth=0.8,
    error_kw={
        "ecolor": COLORS["ink"],
        "elinewidth": 1.35,
        "capsize": 3.5,
        "capthick": 1.2,
        "alpha": 0.72,
    },
)

for idx, (mean_val, sd_val) in enumerate(zip(means, stds, strict=True)):
    ax.text(
        mean_val + sd_val + 0.015,
        idx,
        f"{mean_val:.1%} ± {sd_val:.1%}",
        ha="left",
        va="center",
        fontsize=9.2,
        fontweight="semibold" if idx == 0 else "normal",
        color=COLORS["ink"] if idx == 0 else COLORS["slate"],
    )

ax.set_yticks(y_pos)
ax.set_yticklabels(names)
ax.invert_yaxis()
ax.set_xlim(0, 1.04)
ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
ax.set_xlabel("Mean CV test accuracy (±1 SD across 10 stratified splits)")
ax.set_ylabel("")
ax.set_title("Cross-Validation Accuracy by Baseline Model", loc="left", pad=12)
style_ax(ax, grid_axis="x")

# %% [markdown]
# So as we can see, the top tree-based models achieve closely grouped cross-validation accuracy around **81-83%**.

# %% [markdown]
# ### 5.2. Tune the model with ensemble methods
#
# Let's leverage ensemble voting across our 5 pipelines:
# * **hard voting**: predicted class is the majority vote across estimators
# * **soft voting**: predicted class is the argmax of the average predicted class probabilities

# %%
def build_voting_estimators():
    return [
        ("rfc", make_scaled_pipeline(ensemble.RandomForestClassifier(random_state=0))),
        ("knn", make_scaled_pipeline(neighbors.KNeighborsClassifier())),
        ("xgb", make_scaled_pipeline(XGBClassifier(random_state=0, eval_metric="logloss"))),
        ("lgb", make_scaled_pipeline(lgb.LGBMClassifier(verbosity=-1, random_state=0))),
        (
            "cat",
            make_scaled_pipeline(
                CatBoostClassifier(
                    iterations=100,
                    logging_level="Silent",
                    random_seed=0,
                    allow_writing_files=False,
                )
            ),
        ),
    ]


vote_est = build_voting_estimators()

# Hard vote or majority rules
vote_hard = ensemble.VotingClassifier(estimators=vote_est, voting="hard")
vote_hard_cv = model_selection.cross_validate(vote_hard, X, y, cv=cv_split, return_train_score=True)
vote_hard.fit(X, y)

print(f"Hard Voting Training score mean: {vote_hard_cv['train_score'].mean() * 100:.2f}%")
print(f"Hard Voting Test score mean: {vote_hard_cv['test_score'].mean() * 100:.2f}%")
print(f"Hard Voting Test score 3*std: +/- {vote_hard_cv['test_score'].std() * 100 * 3:.2f}%")
print("-" * 15)

# Soft vote or average probabilities
vote_soft = ensemble.VotingClassifier(estimators=vote_est, voting="soft")
vote_soft_cv = model_selection.cross_validate(vote_soft, X, y, cv=cv_split, return_train_score=True)
vote_soft.fit(X, y)

print(f"Soft Voting Training score mean: {vote_soft_cv['train_score'].mean() * 100:.2f}%")
print(f"Soft Voting Test score mean: {vote_soft_cv['test_score'].mean() * 100:.2f}%")
print(f"Soft Voting Test score 3*std: +/- {vote_soft_cv['test_score'].std() * 100 * 3:.2f}%")
print("-" * 15)

# %% [markdown]
# Now let's run `GridSearchCV` (optimizing `roc_auc` across stratified CV splits) over multi-value hyperparameter grids for each pipeline before combining them.

# %%
grid_param = [
    [
        {
            # RandomForestClassifier
            "clf__criterion": ["gini", "entropy"],
            "clf__max_depth": [6, 8],
            "clf__n_estimators": [100, 200],
        }
    ],
    [
        {
            # KNeighborsClassifier
            "clf__n_neighbors": [5, 7, 9],
            "clf__weights": ["uniform", "distance"],
        }
    ],
    [
        {
            # XGBClassifier
            "clf__learning_rate": [0.03, 0.05],
            "clf__max_depth": [4, 6],
            "clf__min_child_weight": [3, 6],
            "clf__n_estimators": [150],
        }
    ],
    [
        {
            # LightGBMClassifier
            "clf__learning_rate": [0.03, 0.05],
            "clf__n_estimators": [150],
            "clf__num_leaves": [15, 31],
            "clf__max_depth": [6, -1],
        }
    ],
    [
        {
            # CatBoostClassifier
            "clf__depth": [4, 6],
            "clf__learning_rate": [0.03, 0.05],
            "clf__l2_leaf_reg": [3],
            "clf__iterations": [200],
            "clf__thread_count": [4],
        }
    ],
]

start_total = time.perf_counter()
for (_, pipe), param in zip(vote_est, grid_param, strict=True):
    start = time.perf_counter()
    best_search = model_selection.GridSearchCV(
        estimator=pipe, param_grid=param, cv=cv_split, scoring="roc_auc"
    )
    best_search.fit(X, y)
    run = time.perf_counter() - start

    best_param = best_search.best_params_
    clf_name = pipe.named_steps["clf"].__class__.__name__
    print(
        f"Best parameters for {clf_name}: {best_param} "
        f"(ROC-AUC={best_search.best_score_:.4f}, {run:.2f}s)"
    )
    pipe.set_params(**best_param)

run_total = time.perf_counter() - start_total
print(f"Total optimization time was {run_total / 60:.2f} minutes.")
print("-" * 15)

# %%
# Hard vote w/Tuned Hyperparameters
grid_hard = ensemble.VotingClassifier(estimators=vote_est, voting="hard")
grid_hard_cv = model_selection.cross_validate(grid_hard, X, y, cv=cv_split, return_train_score=True)
grid_hard.fit(X, y)

print(
    "Hard Voting w/Tuned Hyperparameters Training score mean: "
    f"{grid_hard_cv['train_score'].mean() * 100:.2f}%"
)
print(
    "Hard Voting w/Tuned Hyperparameters Test score mean: "
    f"{grid_hard_cv['test_score'].mean() * 100:.2f}%"
)
print(
    "Hard Voting w/Tuned Hyperparameters Test score 3*std: +/- "
    f"{grid_hard_cv['test_score'].std() * 100 * 3:.2f}%"
)
print("-" * 15)

# Soft vote w/Tuned Hyperparameters
grid_soft = ensemble.VotingClassifier(estimators=vote_est, voting="soft")
grid_soft_cv = model_selection.cross_validate(grid_soft, X, y, cv=cv_split, return_train_score=True)
grid_soft.fit(X, y)

print(
    "Soft Voting w/Tuned Hyperparameters Training score mean: "
    f"{grid_soft_cv['train_score'].mean() * 100:.2f}%"
)
print(
    "Soft Voting w/Tuned Hyperparameters Test score mean: "
    f"{grid_soft_cv['test_score'].mean() * 100:.2f}%"
)
print(
    "Soft Voting w/Tuned Hyperparameters Test score 3*std: +/- "
    f"{grid_soft_cv['test_score'].std() * 100 * 3:.2f}%"
)
print("-" * 15)

# %% [markdown]
# ### 5.3. Submission
# Let's inspect the predicted survival distribution on the unlabeled test set.

# %%
test_predictions = pl.Series("Survived", grid_soft.predict(X_test).astype(int))
print(
    "Predicted Test Survival Distribution:\n",
    test_predictions.value_counts(normalize=True).sort("Survived"),
)
submit = pl.DataFrame({"PassengerId": test_passenger_ids, "Survived": test_predictions})
# submit.write_csv("../output/submission.csv")

# %% [markdown]
# In practice on the Kaggle public leaderboard, high-dimensional one-hot representations (`Ticket_*`, `Deck_*`, `Embarked_*`) can score slightly below cross-validation (~0.799 historically) when rare categories shift between splits.

# %% [markdown]
# ## Step 6: Drawing conclusions <a id="step6"></a>
# High-cardinality indicator columns (`Ticket_*`, `Deck_*`) allow tree ensembles to memorize small training subgroups whose distributions differ in the test set, a classic sign of **overfitting**.
#
# Generally, on small tabular datasets ($N < 1{,}000$), **simpler, lower-variance representations generalize better**. Remember the mapping of $X$ to $\widetilde{X}$? Let's build a compact feature representation retaining only the most stable, high-signal predictors.
#
# ### 6.1. Simplifying our datasets
#
# #### Dropping Deck, Embarked and Ticket
# Drop the high-variance / redundant dummy groups (`Deck_*`, `Embarked_*`, `Ticket_*`).

# %%
ambiguous_cols = [c for c in X.columns if c.startswith(("Deck_", "Embarked_", "Ticket_"))]
simple_train_df = train_df.drop(ambiguous_cols)
simple_test_df = X_test.drop(ambiguous_cols)

# %% [markdown]
# #### Simplifying Age
# Create the `Young` boolean feature indicating whether the passenger falls in the youngest two MICE age quintiles (`AgeBin_Code < 2`, roughly $\le 26$ years old, ~41% of passengers).

# %%
young_expr = (pl.col("AgeBin_Code") < 2).cast(pl.Int64).alias("Young")
simple_train_df = simple_train_df.with_columns(young_expr).drop("AgeBin_Code")
simple_test_df = simple_test_df.with_columns(young_expr).drop("AgeBin_Code")

# %% [markdown]
# #### Merging Pclass and Sex
# Combine `Pclass` and `Sex` into a 6-level interaction feature and create `k - 1 = 5` non-collinear dummy indicators (`drop_first=True`).

# %%
pclass_sex_expr = pl.format(
    "P{}_{}",
    pl.col("Pclass"),
    pl.col("Sex").replace_strict({0: "Male", 1: "Female"}, return_dtype=pl.String),
).alias("Pclass_Sex")

simple_train_df = encode_dummies(
    simple_train_df.with_columns(pclass_sex_expr).drop("Pclass", "Sex"),
    "Pclass_Sex",
    drop_first=True,
)
simple_test_df = encode_dummies(
    simple_test_df.with_columns(pclass_sex_expr).drop("Pclass", "Sex"),
    "Pclass_Sex",
    drop_first=True,
)

# %%
simple_train_df.sample(5, seed=0)

# %% [markdown]
# ### 6.2. Data formatting
# Separate our compact `X_simple`, `y_simple`, and aligned `X_test_simple` (scaling remains encapsulated inside each `Pipeline`).

# %%
X_simple = simple_train_df.drop("PassengerId", "Survived")
y_simple = simple_train_df["Survived"]
X_test_simple = align_columns(simple_test_df, X_simple.columns, fill_value=False)

# %% [markdown]
# ### 6.3. Hyper-parameter tuning and ensemble methods
# Tune a fresh set of pipelines tailored to the compact feature space and evaluate hard and soft voting.

# %%
simple_vote_est = build_voting_estimators()

start_total = time.perf_counter()
for (_, pipe), param in zip(simple_vote_est, grid_param, strict=True):
    start = time.perf_counter()
    best_search = model_selection.GridSearchCV(
        estimator=pipe, param_grid=param, cv=cv_split, scoring="roc_auc"
    )
    best_search.fit(X_simple, y_simple)
    run = time.perf_counter() - start

    best_param = best_search.best_params_
    clf_name = pipe.named_steps["clf"].__class__.__name__
    print(
        f"Best parameters for {clf_name}: {best_param} "
        f"(ROC-AUC={best_search.best_score_:.4f}, {run:.2f}s)"
    )
    pipe.set_params(**best_param)

run_total = time.perf_counter() - start_total
print(f"Total optimization time was {run_total / 60:.2f} minutes.")
print("-" * 15)

# %%
# Hard vote w/Tuned Hyperparameters (simplified feature set)
simple_grid_hard = ensemble.VotingClassifier(estimators=simple_vote_est, voting="hard")
simple_hard_cv = model_selection.cross_validate(
    simple_grid_hard, X_simple, y_simple, cv=cv_split, return_train_score=True
)
simple_grid_hard.fit(X_simple, y_simple)

print(
    "Hard Voting (Simplified) Training score mean: "
    f"{simple_hard_cv['train_score'].mean() * 100:.2f}%"
)
print(f"Hard Voting (Simplified) Test score mean: {simple_hard_cv['test_score'].mean() * 100:.2f}%")
print(
    "Hard Voting (Simplified) Test score 3*std: +/- "
    f"{simple_hard_cv['test_score'].std() * 100 * 3:.2f}%"
)
print("-" * 15)

# Soft vote w/Tuned Hyperparameters (simplified feature set)
simple_grid_soft = ensemble.VotingClassifier(estimators=simple_vote_est, voting="soft")
simple_soft_cv = model_selection.cross_validate(
    simple_grid_soft, X_simple, y_simple, cv=cv_split, return_train_score=True
)
simple_grid_soft.fit(X_simple, y_simple)

print(
    "Soft Voting (Simplified) Training score mean: "
    f"{simple_soft_cv['train_score'].mean() * 100:.2f}%"
)
print(f"Soft Voting (Simplified) Test score mean: {simple_soft_cv['test_score'].mean() * 100:.2f}%")
print(
    "Soft Voting (Simplified) Test score 3*std: +/- "
    f"{simple_soft_cv['test_score'].std() * 100 * 3:.2f}%"
)
print("-" * 15)

# %% [markdown]
# Notice how the simplified representation shrinks the train-test generalization gap substantially while maintaining strong cross-validation accuracy.

# %% [markdown]
# ### 6.4. Submission
# Prepare the final test-set predictions from the simplified ensemble.

# %%
simple_predictions = pl.Series("Survived", simple_grid_soft.predict(X_test_simple).astype(int))
print(
    "Predicted Test Survival Distribution:\n",
    simple_predictions.value_counts(normalize=True).sort("Survived"),
)
submit = pl.DataFrame({"PassengerId": test_passenger_ids, "Survived": simple_predictions})
# submit.write_csv("../output/submission.csv")

# %% [markdown]
# ## Changelog
# * **v3:** Migrated data manipulation and feature engineering from `pandas` to `polars`.
# * **v2:** Modernized for Python 3.14; replaced sample-vector JSD with bootstrap histogram/PMF JSD; fixed 1-way ANOVA (`Continuous ~ C(Group)`) and $\chi^2$ categorical analysis; eliminated train-test and pre-CV scaling leakage via `IterativeImputer` (MICE), `Pipeline(StandardScaler(), ...)`, and `StratifiedShuffleSplit`; updated external references.
# * **v1:** Initial submission.

# %% [markdown]
# *Comments and critical feedback are always welcome.*
#
