"""Matplotlib theme and figure builders for the Titanic notebook."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, PercentFormatter
from matplotlib.typing import LineStyleType
from sklearn.metrics import accuracy_score, confusion_matrix

from titanic_helpers.stats import corp_brier_decomposition, pairwise_corr

COLORS: dict[str, str] = {
    "canvas": "#FFFFFF",
    "track": "#F1F5F9",
    "grid": "#EEF2F6",
    "spine": "#CBD5E1",
    "muted": "#64748B",
    "slate": "#334155",
    "ink": "#0F172A",
    "train": "#1D4ED8",
    "test": "#B45309",
    "survived": "#0F766E",
    "survived_soft": "#CCFBF1",
    "perished": "#94A3B8",
    "perished_dark": "#475569",
    "accent": "#4F46E5",
}

CORR_CMAP = LinearSegmentedColormap.from_list(
    "corr_diverging",
    ["#B91C1C", "#F87171", "#F8FAFC", "#5EEAD4", "#0F766E"],
)
CONFUSION_CMAP = LinearSegmentedColormap.from_list(
    "confusion_blue",
    ["#F8FAFC", "#DBEAFE", "#93C5FD", "#3B82F6", "#1D4ED8"],
)

DASHED_RULE: tuple[int, tuple[int, int]] = (0, (4, 3))

SURVIVAL_LABELS: dict[int, str] = {0: "Did not survive", 1: "Survived"}
EMBARKED_LABELS: dict[str, str] = {"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}
SEX_LABELS: dict[str, str] = {"male": "Male", "female": "Female"}
PCLASS_LABELS: dict[int, str] = {1: "1st Class", 2: "2nd Class", 3: "3rd Class"}

ABLATION_PALETTE: dict[str, str] = {
    "Logistic Regression": COLORS["train"],
    "Calibrated SVC": COLORS["accent"],
    "Random Forest": COLORS["survived"],
    "XGBoost": COLORS["ink"],
    "CatBoost": COLORS["perished_dark"],
}


def apply_theme() -> None:
    """Apply the notebook's Matplotlib/Seaborn visual theme."""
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


def _marker_handle(color: str, label: str, *, marker: str = "o", size: float = 7.2) -> Line2D:
    return Line2D(
        [0],
        [0],
        marker=marker,
        linestyle="None",
        markersize=size,
        markerfacecolor=color,
        markeredgecolor=COLORS["canvas"],
        markeredgewidth=1.0,
        label=label,
    )


def _line_handle(
    color: str,
    label: str,
    *,
    linewidth: float = 2.0,
    linestyle: LineStyleType = "-",
) -> Line2D:
    return Line2D([0], [0], color=color, linewidth=linewidth, linestyle=linestyle, label=label)


def _style_ax(
    ax: Axes,
    *,
    grid_axis: str | None = "y",
    hide_left: bool = False,
    hide_bottom: bool = False,
) -> Axes:
    """Hide top/right spines and configure subtle gridlines."""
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


def _add_header(
    fig: Figure,
    title: str,
    subtitle: str | None = None,
    *,
    legend_handles: Sequence[Artist] | None = None,
    left: float = 0.012,
) -> None:
    """Reserve a uniform inch-scaled header band for title, subtitle, and optional legend."""
    _, fig_h = fig.get_size_inches()
    header_in = 0.42 + (0.28 if subtitle else 0.0) + (0.30 if legend_handles else 0.0)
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
            color=COLORS["muted"],
        )
        cursor_y -= 0.25 / fig_h

    if legend_handles:
        fig.legend(
            handles=list(legend_handles),
            loc="upper left",
            bbox_to_anchor=(left - 0.004, cursor_y),
            ncol=len(legend_handles),
            handlelength=1.25,
            handletextpad=0.5,
            columnspacing=1.4,
            borderaxespad=0.0,
            fontsize=8.8,
        )


def _plot_survival_rate_ax(
    ax: Axes,
    dataset: pl.DataFrame,
    feature: str,
    *,
    order: Sequence[Any],
    labels: Mapping[Any, str] | None = None,
    title: str,
    show_ylabel: bool = True,
) -> float:
    """Plot survival rate bars with 95% bootstrap CI error bars and sample counts."""
    valid = dataset.select(feature, "Survived").drop_nulls()
    cats = list(order)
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
        linestyle=DASHED_RULE,
        linewidth=1.0,
        alpha=0.85,
        zorder=1,
    )

    for idx, cat in enumerate(cats):
        rate = means_map.get(cat, 0.0)
        label_y = min(max(rate, ci_tops.get(idx, rate)) + 0.025, 1.07)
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
    ax.set_title(title, loc="left", pad=9, color=COLORS["slate"])
    _style_ax(ax, grid_axis="y", hide_left=True)
    return baseline


def plot_missingness_comparison(train_df: pl.DataFrame, test_df: pl.DataFrame) -> None:
    """Plot side-by-side missingness bars for features with nulls in Train or Test."""
    feature_cols = [c for c in test_df.columns if c != "PassengerId"]
    incomplete_rows = (
        pl.DataFrame(
            {
                "Feature": feature_cols,
                "Train Nulls": [int(train_df[c].null_count()) for c in feature_cols],
                "Test Nulls": [int(test_df[c].null_count()) for c in feature_cols],
            }
        )
        .filter((pl.col("Train Nulls") > 0) | (pl.col("Test Nulls") > 0))
        .with_columns(
            (pl.col("Train Nulls") / len(train_df)).alias("train_rate"),
            (pl.col("Test Nulls") / len(test_df)).alias("test_rate"),
        )
        .with_columns(pl.max_horizontal("train_rate", "test_rate").alias("max_rate"))
        .sort("max_rate", descending=True)
    )
    n_complete = len(feature_cols) - len(incomplete_rows)

    fig, ax = plt.subplots(figsize=(10.5, 3.8), constrained_layout=True)
    y_pos = np.arange(len(incomplete_rows))
    bar_h = 0.30
    shift = bar_h / 2 + 0.02

    split_bars = [
        (
            -shift,
            incomplete_rows["train_rate"].to_numpy(),
            incomplete_rows["Train Nulls"].to_list(),
            COLORS["train"],
        ),
        (
            shift,
            incomplete_rows["test_rate"].to_numpy(),
            incomplete_rows["Test Nulls"].to_list(),
            COLORS["test"],
        ),
    ]
    for offset, rates, counts, color in split_bars:
        ax.barh(y_pos + offset, np.ones_like(rates), height=bar_h, color=COLORS["track"])
        ax.barh(y_pos + offset, rates, height=bar_h, color=color, linewidth=0, zorder=3)
        for idx, (rate, count) in enumerate(zip(rates, counts, strict=True)):
            ax.text(
                rate + 0.014,
                idx + offset,
                f"{rate:.1%}  ({count:,})" if count > 0 else "0%",
                ha="left",
                va="center",
                fontsize=8.5,
                fontweight="semibold" if count > 0 else "normal",
                color=color if count > 0 else COLORS["muted"],
            )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(
        incomplete_rows["Feature"].to_list(), fontweight="medium", color=COLORS["ink"]
    )
    ax.invert_yaxis()
    ax.set_xlim(0, 1.02)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_xlabel("Share of missing rows")
    _style_ax(ax, grid_axis="x", hide_bottom=True)

    _add_header(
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
    plt.show()


def plot_effect_size_comparison(assoc_df: pl.DataFrame, n_train: int, n_test: int) -> None:
    """Plot a grouped dumbbell comparison of Train vs. Test feature-feature effect sizes."""

    def _sorted_block(metric: str) -> pl.DataFrame:
        return (
            assoc_df.filter(pl.col("Metric") == metric)
            .with_columns(pl.max_horizontal("Train", "Test").alias("_ord"))
            .sort("_ord", descending=True)
        )

    omega_block = _sorted_block("ANOVA omega^2")
    v_block = _sorted_block("Bergsma Cramer's V")

    fig, ax = plt.subplots(figsize=(10.5, 5.4), constrained_layout=True)

    y_ticks: list[float] = []
    y_labels: list[str] = []
    tr_pts: list[float] = []
    te_pts: list[float] = []

    section_specs = [
        ("ANOVA ω²  (Categorical → Continuous, unbiased)", omega_block, 0.0),
        (
            "Bergsma Cramér's Ṽ  (Categorical ↔ Categorical, bias-corrected)",
            v_block,
            len(omega_block) + 1.25,
        ),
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
            y_ticks.append(y_start + offset)
            y_labels.append(pair_str.replace("<->", "↔").replace("->", "→"))
            tr_pts.append(float(tr_v))
            te_pts.append(float(te_v))

    y_arr = np.array(y_ticks)
    tr_arr = np.array(tr_pts)
    te_arr = np.array(te_pts)

    ax.hlines(y_arr, 0.0, 0.42, color=COLORS["grid"], linewidth=0.75, zorder=1)
    ax.hlines(
        y_arr,
        np.minimum(tr_arr, te_arr),
        np.maximum(tr_arr, te_arr),
        color=COLORS["spine"],
        linewidth=2.6,
        zorder=2,
    )
    for vals, color in ((tr_arr, COLORS["train"]), (te_arr, COLORS["test"])):
        ax.scatter(
            vals,
            y_arr,
            color=color,
            s=78,
            edgecolors=COLORS["canvas"],
            linewidths=1.3,
            zorder=4,
        )

    for y, tr_v, te_v in zip(y_ticks, tr_pts, te_pts, strict=True):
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
    _style_ax(ax, grid_axis="x", hide_left=True, hide_bottom=True)

    _add_header(
        fig,
        "Bias-Corrected Feature Associations Hold Steady Across Splits",
        (
            "Finite-sample bias-corrected effect sizes in Train vs. Test · "
            "Strong Pclass → Fare link supports conditional imputation"
        ),
        legend_handles=[
            _marker_handle(COLORS["train"], f"Train (n = {n_train:,})"),
            _marker_handle(COLORS["test"], f"Test (n = {n_test:,})"),
        ],
    )
    plt.show()


def plot_numerical_correlations(train_df: pl.DataFrame, test_df: pl.DataFrame) -> None:
    """Plot matched-scale lower-triangle Pearson correlation heatmaps for Train and Test."""
    fig, (ax1, ax2, cax) = plt.subplots(
        1,
        3,
        figsize=(10.6, 4.7),
        gridspec_kw={"width_ratios": [1.0, 1.0, 0.045]},
        constrained_layout=True,
    )

    train_num_cols = ["Age", "Fare", "Parch", "SibSp", "Survived"]
    test_num_cols = ["Age", "Fare", "Parch", "SibSp"]
    corr_train_lower = pairwise_corr(train_df, train_num_cols).drop("feature").to_numpy()[1:, :-1]
    mask_train = np.triu(np.ones_like(corr_train_lower, dtype=bool), k=1)

    corr_test_padded = np.full((4, 4), np.nan, dtype=float)
    corr_test_padded[:3, :3] = (
        pairwise_corr(test_df, test_num_cols).drop("feature").to_numpy()[1:, :-1]
    )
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

    _add_header(
        fig,
        "Linear Correlations Across Raw Numerical Features",
        "Pairwise Pearson r (lower triangle) · Matched cell scales across Train and Test splits",
    )
    plt.show()


def plot_age_survival_distribution(dataset: pl.DataFrame) -> None:
    """Compare Age kernel densities by survival outcome with child and young-adult callouts."""
    valid = dataset.select("Age", "Survived").drop_nulls()
    perished_vals = valid.filter(pl.col("Survived") == 0)["Age"].to_numpy()
    survived_vals = valid.filter(pl.col("Survived") == 1)["Age"].to_numpy()
    med_perished = float(np.median(perished_vals))
    med_survived = float(np.median(survived_vals))

    fig, ax = plt.subplots(figsize=(10.6, 4.3), constrained_layout=True)

    ax.axvspan(0, 12, color=COLORS["survived_soft"], alpha=0.42, zorder=0)
    ax.axvline(12, color=COLORS["survived"], linestyle=":", linewidth=1.0, alpha=0.75, zorder=2)

    for vals, color, alpha, lw, zorder in (
        (perished_vals, COLORS["perished_dark"], 0.14, 2.0, 3),
        (survived_vals, COLORS["survived"], 0.18, 2.2, 4),
    ):
        sns.kdeplot(
            vals,
            ax=ax,
            color=color,
            fill=True,
            alpha=alpha,
            linewidth=lw,
            bw_adjust=0.85,
            clip=(0, None),
            zorder=zorder,
        )

    ax.axvline(
        med_survived,
        color=COLORS["muted"],
        linestyle=DASHED_RULE,
        linewidth=1.0,
        alpha=0.85,
        zorder=2,
    )

    top_y = ax.get_ylim()[1] * 1.16
    ax.set_ylim(0, top_y)
    ax.set_xlim(0, 82)

    child_rate = float(valid.filter(pl.col("Age") <= 12).select(pl.col("Survived").mean()).item())
    ya_rate = float(
        valid.filter((pl.col("Age") >= 19) & (pl.col("Age") <= 26))
        .select(pl.col("Survived").mean())
        .item()
    )
    median_note = (
        f"Identical medians ({med_survived:.0f} yr)"
        if round(med_perished) == round(med_survived)
        else f"Medians: {med_perished:.0f} vs. {med_survived:.0f} yr"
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
        f"{median_note}\nYoung adults 19\u201326: {ya_rate:.1%} survived",
        ha="left",
        va="top",
        fontsize=8.3,
        color=COLORS["muted"],
    )

    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Normalized density")
    _style_ax(ax, grid_axis="y", hide_left=True)

    _add_header(
        fig,
        "Age Alone Masks a Sharp Child-Survival Advantage",
        (
            "Overlaid kernel densities by outcome · "
            "Identical medians hide the ≤12 spike and 19\u201326 dip"
        ),
        legend_handles=[
            _line_handle(
                COLORS["survived"], f"Survived (n = {len(survived_vals):,})", linewidth=2.2
            ),
            _line_handle(
                COLORS["perished_dark"],
                f"Did not survive (n = {len(perished_vals):,})",
                linewidth=2.0,
            ),
        ],
    )
    plt.show()


def plot_fare_transformation(train_eda: pl.DataFrame) -> None:
    """Compare raw group ticket fare against log1p(FarePerPerson) with skewness callouts."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2), constrained_layout=True)
    raw_fare = train_eda["Fare"]
    log_fpp = train_eda.select(pl.col("FarePerPerson").clip(lower_bound=0.0).log1p())[
        "FarePerPerson"
    ]
    raw_skew = float(raw_fare.skew(bias=False) or 0.0)
    log_skew = float(log_fpp.skew(bias=False) or 0.0)

    fare_panels = [
        (
            ax1,
            raw_fare,
            raw_skew,
            "Raw group ticket fare (£)",
            "Before · Raw group fare",
            COLORS["train"],
            True,
        ),
        (
            ax2,
            log_fpp,
            log_skew,
            "Log per-person fare, log(1 + Fare / group size)",
            "After · Per-person log fare",
            COLORS["survived"],
            False,
        ),
    ]
    for ax, vals, skew, xlabel, title, color, is_gbp in fare_panels:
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
        ax.axvline(med, color=color, linestyle=DASHED_RULE, linewidth=1.2, alpha=0.9)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
        x_span = ax.get_xlim()[1] - ax.get_xlim()[0]
        med_str = f"£{med:.2f}" if is_gbp else f"{med:.2f}"
        ax.text(
            med + 0.025 * x_span,
            ax.get_ylim()[1] * 0.93,
            f"Median {med_str}\nSkewness = {skew:.2f}",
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
        _style_ax(ax, grid_axis="y", hide_left=True)

    _add_header(
        fig,
        "Dividing by Ticket Group Size & Log-Scaling Removes Fare Skew",
        (
            f"Skewness drops from {raw_skew:.2f} to {log_skew:.2f} "
            "while keeping high-fare shared-ticket passengers intact"
        ),
    )
    plt.show()


def plot_survival_overview_grid(train_eda: pl.DataFrame) -> None:
    """Plot the 2x3 overview of survival rates across key categorical and domain signals."""
    enriched = train_eda.with_columns(
        pl.when(pl.col("Family_Size") == 1)
        .then(pl.lit("Solo (1)"))
        .when(pl.col("Family_Size") <= 4)
        .then(pl.lit("Small (2\u20134)"))
        .otherwise(pl.lit("Large (5+)"))
        .alias("FamilyGroup")
    )
    panel_specs: list[tuple[str, Sequence[Any], Mapping[Any, str] | None, str]] = [
        ("Sex", ["male", "female"], SEX_LABELS, "Sex"),
        ("Pclass", [1, 2, 3], PCLASS_LABELS, "Passenger Class"),
        ("Embarked", ["S", "C", "Q"], EMBARKED_LABELS, "Port of Embarkation"),
        ("HasCabin", [0, 1], {0: "No Cabin", 1: "Has Cabin"}, "Cabin Recorded"),
        ("Title", ["Mr", "Rare", "Master", "Miss", "Mrs"], None, "Passenger Title"),
        ("FamilyGroup", ["Solo (1)", "Small (2\u20134)", "Large (5+)"], None, "Family Size Bucket"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(12.4, 8.0), sharey=True, constrained_layout=True)
    baseline = 0.0
    for idx, (ax, (feature, order, labels, title)) in enumerate(
        zip(axes.flat, panel_specs, strict=True)
    ):
        rate = _plot_survival_rate_ax(
            ax,
            enriched,
            feature,
            order=order,
            labels=labels,
            title=title,
            show_ylabel=(idx % 3 == 0),
        )
        if idx == 0:
            baseline = rate

    _add_header(
        fig,
        "Survival Splits Sharply Along Sex, Class, Title, Cabin & Family Size",
        "Observed survival rates with 95% bootstrap CI error bars across key domain features",
        legend_handles=[
            Patch(facecolor=COLORS["survived"], label="At or above avg"),
            Patch(facecolor=COLORS["perished"], label="Below avg"),
            _line_handle(
                COLORS["muted"],
                f"Overall avg ({baseline:.1%})",
                linewidth=1.1,
                linestyle=DASHED_RULE,
            ),
        ],
    )
    plt.show()


def plot_sex_pclass_age_interaction(train_df: pl.DataFrame) -> None:
    """Plot 2x3 normalized survival tracks for Sex x Pclass x Age Group."""
    train_surv_rate = float(train_df.select(pl.col("Survived").mean()).item())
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
    engine = fig.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        engine.set(h_pad=0.14)

    x_idx = np.arange(len(age_band_order))
    for r_idx, (sex_val, sex_name) in enumerate([("male", "Male"), ("female", "Female")]):
        for c_idx, (pc_val, pc_name) in enumerate(PCLASS_LABELS.items()):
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
                linestyle=DASHED_RULE,
                linewidth=0.9,
                alpha=0.75,
                zorder=3,
            )

            for xi, (tot, rate) in enumerate(zip(totals, rates, strict=True)):
                ax.text(
                    xi,
                    1.035,
                    f"n={tot}",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    color=COLORS["muted"] if tot > 0 else COLORS["spine"],
                )
                if tot > 0:
                    inside = rate >= 0.24
                    ax.text(
                        xi,
                        rate - 0.06 if inside else rate + 0.035,
                        f"{rate:.0%}",
                        ha="center",
                        va="top" if inside else "bottom",
                        fontsize=7.8,
                        fontweight="semibold" if inside else "medium",
                        color=COLORS["canvas"] if inside else COLORS["slate"],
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
            _style_ax(ax, grid_axis="y", hide_left=True)

    _add_header(
        fig,
        "Survival Rates Across Sex, Passenger Class, and Age Group",
        "Normalized survival share per subgroup (subgroup n shown above each bar)",
        legend_handles=[
            Patch(facecolor=COLORS["survived"], label=SURVIVAL_LABELS[1]),
            Patch(facecolor=COLORS["track"], label=SURVIVAL_LABELS[0]),
            _line_handle(
                COLORS["muted"],
                f"Overall avg ({train_surv_rate:.1%})",
                linewidth=1.0,
                linestyle=DASHED_RULE,
            ),
        ],
    )
    plt.show()


def plot_baseline_cv_comparison(
    baseline_df: pl.DataFrame,
    model_families: Mapping[str, str],
) -> None:
    """Plot RSKF vs. SGKF (TravelGroup-grouped) accuracy as a dot-and-interval chart."""
    fig, ax = plt.subplots(figsize=(11.0, 5.4), constrained_layout=True)
    names = baseline_df["Model"].to_list()
    rskf_acc = baseline_df["RSKF Acc"].to_numpy()
    rskf_sd = baseline_df["RSKF SD"].to_numpy()
    sgkf_acc = baseline_df["SGKF Acc"].to_numpy()

    y_pos = np.arange(len(names), dtype=float)
    display_names = [f"{n}  ({model_families.get(n, '')})" for n in names]

    x_data_min = min(0.785, float(np.min(np.minimum(rskf_acc - rskf_sd, sgkf_acc))) - 0.008)
    x_data_max = max(0.868, float(np.max(np.maximum(rskf_acc + rskf_sd, sgkf_acc))) + 0.006)
    col_rskf_x = x_data_max + 0.014
    col_sgkf_x = x_data_max + 0.032
    x_right = x_data_max + 0.044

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

    ax.axvline(x_data_max + 0.003, color=COLORS["grid"], linewidth=0.9, zorder=1)
    for col_x, label, color in (
        (col_rskf_x, "RSKF", COLORS["train"]),
        (col_sgkf_x, "SGKF", COLORS["survived"]),
    ):
        ax.text(
            col_x,
            -0.68,
            label,
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="semibold",
            color=color,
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
    ax.set_xlim(x_data_min, x_right)
    ax.set_xticks([0.79, 0.81, 0.83, 0.85, 0.87])
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_xlabel(
        "Cross-validation accuracy",
        x=(0.5 * (x_data_min + x_data_max) - x_data_min) / (x_right - x_data_min),
    )
    _style_ax(ax, grid_axis="x", hide_left=True, hide_bottom=True)

    _add_header(
        fig,
        "Five Model Families Span Linear, Kernel, Neural, Tree & Foundation Paradigms",
        (
            "Inductive CV accuracy across 8 models · "
            "TabICL v2 leads strictly unseen TravelGroup generalization (SGKF) with zero tuning"
        ),
        legend_handles=[
            _marker_handle(COLORS["train"], "RepeatedStratifiedKFold (5\u00d75, ±1 SD)"),
            _marker_handle(
                COLORS["survived"],
                "StratifiedGroupKFold (TravelGroup-grouped)",
                marker="D",
                size=6.2,
            ),
        ],
    )
    plt.show()


def plot_ablation_progression(
    ablation_df: pl.DataFrame,
    model_names: Sequence[str],
    *,
    selected_idx: int = 3,
) -> None:
    """Plot feature-ablation progression with de-overlapped end-of-line model labels."""
    fig, ax = plt.subplots(figsize=(10.8, 4.9), constrained_layout=True)
    x_steps = np.arange(len(ablation_df), dtype=float)
    last_x = float(x_steps[-1])
    step_tick_labels = [
        "1. Raw\nclean",
        "2. + Title &\nFamily",
        "3. + Per-Person\nFare & Ticket",
        "4. Engineered\n(compact)",
        "5. + Sparse Deck\n& TicketPrefix",
    ]

    ax.axvspan(
        selected_idx - 0.32,
        selected_idx + 0.32,
        color=COLORS["survived_soft"],
        alpha=0.35,
        zorder=0,
    )

    end_points: list[tuple[float, str, str]] = []
    for m_name in model_names:
        vals = ablation_df[m_name].to_numpy()
        color = ABLATION_PALETTE.get(m_name, COLORS["slate"])
        ax.plot(
            x_steps,
            vals,
            marker="o",
            linewidth=2.1,
            markersize=6.4,
            markeredgecolor=COLORS["canvas"],
            markeredgewidth=1.2,
            color=color,
            zorder=4,
        )
        end_points.append((float(vals[-1]), m_name, color))

    end_points.sort(key=lambda item: item[0])
    top_model = end_points[-1][1]
    min_sep = 0.0026
    adjusted_ys = [pt[0] for pt in end_points]
    for i in range(1, len(adjusted_ys)):
        if adjusted_ys[i] - adjusted_ys[i - 1] < min_sep:
            adjusted_ys[i] = adjusted_ys[i - 1] + min_sep

    for (y_end, m_name, color), y_adj in zip(end_points, adjusted_ys, strict=True):
        if abs(y_adj - y_end) > 0.0005:
            ax.plot(
                [last_x + 0.06, last_x + 0.16],
                [y_end, y_adj],
                color=COLORS["spine"],
                linewidth=0.8,
                zorder=2,
            )
        ax.text(
            last_x + 0.19,
            y_adj,
            f"{m_name}  ({y_end:.1%})",
            ha="left",
            va="center",
            fontsize=8.5,
            fontweight="semibold" if m_name == top_model else "medium",
            color=color,
        )

    ymin, ymax = ax.get_ylim()
    y_top = max(ymax, max(adjusted_ys)) + 0.0052
    ax.set_ylim(ymin - 0.002, y_top)
    ax.text(
        float(selected_idx),
        y_top - 0.0008,
        "Selected",
        ha="center",
        va="top",
        fontsize=8.2,
        fontweight="semibold",
        color=COLORS["survived"],
    )

    ax.set_xlim(-0.22, last_x + 1.45)
    ax.set_xticks(x_steps)
    ax.set_xticklabels(step_tick_labels[: len(x_steps)])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
    ax.set_ylabel("Mean 5\u00d75 RSKF accuracy")
    _style_ax(ax, grid_axis="y", hide_left=True)

    _add_header(
        fig,
        "Compact Domain Features Lift Every Model Family",
        (
            "Leakage-free 5\u00d75 RSKF accuracy across ablation blocks · "
            "Sparse Deck/TicketPrefix dummies hurt mean accuracy"
        ),
    )
    plt.show()


def plot_block_importance(imp_df: pl.DataFrame) -> None:
    """Plot Block/Grouped OOF Permutation Importance alongside LOCO refit Brier impact."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4), sharey=True, constrained_layout=True)
    y_pos = np.arange(len(imp_df), dtype=float)
    blocks = imp_df["Feature Block"].to_list()
    perm_brier = imp_df["Block Perm ΔBrier"].to_numpy()
    perm_sd = imp_df["Perm SD"].to_numpy()
    loco_brier = imp_df["LOCO ΔBrier"].to_numpy()

    for ax, vals, sds, xlabel, title, color in (
        (
            ax1,
            perm_brier,
            perm_sd,
            "OOF Brier increase when block jointly permuted",
            "Joint Block Permutation (preserves within-block correlation)",
            COLORS["train"],
        ),
        (
            ax2,
            loco_brier,
            None,
            "OOF Brier increase when block dropped & refit",
            "LOCO Refit Importance (conditional unique value)",
            COLORS["survived"],
        ),
    ):
        hi = float(np.max(vals + (sds if sds is not None else 0.0)))
        lo = min(-0.002, float(np.min(vals - (sds if sds is not None else 0.0))) - 0.002)
        span = max(hi - lo, 0.02)
        ax.hlines(y_pos, lo, hi + 0.22 * span, color=COLORS["grid"], linewidth=0.75, zorder=1)
        ax.axvline(0.0, color=COLORS["slate"], linewidth=0.9, alpha=0.7, zorder=2)

        for idx, val in enumerate(vals):
            is_pos = val > 0.001
            c = color if is_pos else COLORS["perished"]
            if sds is not None:
                sd = float(sds[idx])
                ax.hlines(
                    idx,
                    val - sd,
                    val + sd,
                    color=c,
                    linewidth=5.6,
                    alpha=0.20,
                    capstyle="round",
                    zorder=2,
                )
            ax.hlines(idx, 0.0, val, color=c, linewidth=2.2, zorder=3)
            ax.scatter(
                val,
                idx,
                color=c,
                s=76,
                edgecolors=COLORS["canvas"],
                linewidths=1.2,
                zorder=5,
            )
            x_txt = max(val + (float(sds[idx]) if sds is not None else 0.0), 0.0) + 0.025 * span
            ax.text(
                x_txt,
                idx,
                f"{val:+.4f}",
                ha="left",
                va="center",
                fontsize=8.4,
                fontweight="semibold" if is_pos else "normal",
                color=COLORS["ink"] if is_pos else COLORS["muted"],
            )

        ax.set_xlim(lo, hi + 0.24 * span)
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left", fontsize=9.6, color=COLORS["slate"])
        _style_ax(ax, grid_axis="x", hide_left=True, hide_bottom=True)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(blocks, color=COLORS["ink"], fontweight="medium")
    ax1.invert_yaxis()

    _add_header(
        fig,
        "Grouped Feature Importance Without Off-Manifold Extrapolation",
        (
            "Correlated raw inputs (e.g. Sex + Name/Title) are evaluated jointly as domain blocks "
            "via OOF Brier increase (higher = more important)"
        ),
    )
    plt.show()


def _plot_confusion_panel(ax: Axes, y_true: np.ndarray, oof_pred: np.ndarray, acc: float) -> None:
    cm = confusion_matrix(y_true, oof_pred)
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    annot_labels = np.array(
        [[f"{cm[i, j]}\n({cm_norm[i, j]:.1%})" for j in range(2)] for i in range(2)]
    )
    sns.heatmap(
        cm_norm,
        ax=ax,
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
    ax.set_xticklabels(["Predicted\nPerished", "Predicted\nSurvived"])
    ax.set_yticklabels(["Actual\nPerished", "Actual\nSurvived"], rotation=0)
    ax.set_title(f"Confusion Matrix · Acc = {acc:.1%}", loc="left", color=COLORS["slate"])


def _plot_corp_calibration_panel(
    ax: Axes,
    y_true: np.ndarray,
    oof_prob: np.ndarray,
) -> tuple[float, float, float, float]:
    corp = corp_brier_decomposition(y_true, oof_prob)
    diag = np.linspace(0.0, 1.0, 50)
    ax.fill_between(
        diag,
        np.clip(diag - 0.05, 0.0, 1.0),
        np.clip(diag + 0.05, 0.0, 1.0),
        color=COLORS["track"],
        alpha=0.9,
        zorder=0,
    )
    ax.plot([0, 1], [0, 1], linestyle=DASHED_RULE, color=COLORS["muted"], linewidth=1.0, zorder=1)
    hist_counts, hist_edges = np.histogram(oof_prob, bins=16, range=(0.0, 1.0))
    hist_heights = 0.14 * (hist_counts / max(int(hist_counts.max()), 1))
    ax.bar(
        hist_edges[:-1],
        hist_heights,
        width=np.diff(hist_edges) * 0.86,
        align="edge",
        color=COLORS["train"],
        alpha=0.18,
        linewidth=0,
        zorder=2,
    )
    ax.plot(
        corp.p_sorted,
        corp.p_iso,
        linewidth=2.2,
        color=COLORS["train"],
        zorder=4,
        label="CORP isotonic",
    )
    ax.text(
        0.04,
        0.95,
        (
            f"Brier = {corp.brier:.4f}\n"
            f"DSC   = {corp.dsc:.4f}  (↑)\n"
            f"MCB   = {corp.mcb:.4f}  (↓)\n"
            f"Spiegelhalter p = {corp.spiegelhalter_p:.2f}"
        ),
        ha="left",
        va="top",
        fontsize=8.2,
        fontweight="medium",
        color=COLORS["ink"],
        family="monospace",
    )
    ax.text(
        0.96,
        0.16,
        "Prediction density",
        ha="right",
        va="bottom",
        fontsize=7.6,
        color=COLORS["muted"],
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_box_aspect(1)
    ax.set_xlabel("Predicted survival prob.")
    ax.set_ylabel("PAV isotonic event freq.")
    ax.set_title("CORP Reliability Diagram", loc="left", color=COLORS["slate"])
    _style_ax(ax, grid_axis="both")
    return corp.brier, corp.dsc, corp.mcb, corp.spiegelhalter_p


def _plot_threshold_panel(
    ax: Axes,
    thresholds: np.ndarray,
    thresh_accs: np.ndarray,
    acc_at_half: float,
    best_t: float,
    best_acc: float,
) -> None:
    y_floor = float(np.min(thresh_accs)) - 0.004
    y_ceil = float(np.max(thresh_accs)) + 0.0065
    ax.fill_between(
        thresholds, y_floor, thresh_accs, color=COLORS["survived"], alpha=0.09, zorder=1
    )
    ax.plot(thresholds, thresh_accs, color=COLORS["survived"], linewidth=2.1, zorder=3)
    ax.axvline(0.5, color=COLORS["muted"], linestyle=DASHED_RULE, linewidth=1.0, zorder=2)
    for tx, ty, color in ((0.5, acc_at_half, COLORS["train"]), (best_t, best_acc, COLORS["test"])):
        ax.scatter(
            [tx],
            [ty],
            color=color,
            s=58,
            edgecolors=COLORS["canvas"],
            linewidths=1.2,
            zorder=5,
        )
    ax.text(
        0.488,
        y_floor + 0.0022,
        f"Default t = 0.50\n{acc_at_half:.1%} acc",
        ha="right",
        va="bottom",
        fontsize=8.2,
        fontweight="semibold",
        color=COLORS["train"],
    )
    text_x = 0.68 if best_t < 0.58 else 0.65
    ax.annotate(
        f"Sample peak\nt = {best_t:.2f} ({best_acc:.1%})",
        xy=(best_t, best_acc),
        xytext=(text_x, y_ceil - 0.0014),
        ha="right",
        va="top",
        fontsize=8.1,
        fontweight="medium",
        color=COLORS["test"],
        arrowprops={"arrowstyle": "-", "color": COLORS["test"], "linewidth": 0.9, "alpha": 0.8},
    )
    ax.set_ylim(y_floor, y_ceil)
    ax.set_xlim(0.29, 0.71)
    ax.set_box_aspect(1)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("OOF accuracy")
    ax.set_title("Threshold Sensitivity", loc="left", color=COLORS["slate"])
    _style_ax(ax, grid_axis="both")


def plot_oof_diagnostics(
    y_true: np.ndarray,
    oof_prob: np.ndarray,
    oof_pred: np.ndarray,
    *,
    title_subject: str = "Stage-1 Inductive GES Ensemble",
) -> None:
    """Plot 3-panel OOF diagnostics: Confusion Matrix, CORP Reliability, Threshold Sensitivity."""
    thresholds = np.linspace(0.30, 0.70, 81)
    thresh_accs = np.array(
        [accuracy_score(y_true, (oof_prob >= t).astype(int)) for t in thresholds]
    )
    best_idx = int(np.argmax(thresh_accs))
    best_t = float(thresholds[best_idx])
    best_acc = float(thresh_accs[best_idx])
    acc_at_half = float(accuracy_score(y_true, oof_pred))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.9), constrained_layout=True)
    _plot_confusion_panel(ax1, y_true, oof_pred, acc_at_half)
    brier_val, dsc_val, mcb_val, sp_p = _plot_corp_calibration_panel(ax2, y_true, oof_prob)
    _plot_threshold_panel(ax3, thresholds, thresh_accs, acc_at_half, best_t, best_acc)

    _add_header(
        fig,
        f"Out-of-Fold Diagnostics: {title_subject}",
        (
            f"CORP Brier = {brier_val:.4f} (DSC = {dsc_val:.4f}, MCB = {mcb_val:.4f}, "
            f"Spiegelhalter p = {sp_p:.2f}) · Keeping calibrated t = 0.50"
        ),
    )
    plt.show()


def plot_subgroup_uncertainty_and_gains(
    delta_df: pl.DataFrame,
    conformal_df: pl.DataFrame,
    *,
    alpha: float = 0.10,
) -> None:
    """Plot Stage-1 -> Stage-2 subgroup error reduction beside Mondrian conformal uncertainty."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.2), constrained_layout=True)

    # Left panel: subgroup error counts before vs. after Stage-2 Hierarchical Group GLMM
    top_err = delta_df.head(6)
    labels_l = [
        f"{SEX_LABELS.get(str(s), s)} · P{pc} ({ab})"
        for s, pc, ab in top_err.select("Sex", "Pclass", "AgeBucket").iter_rows()
    ]
    ind_err = top_err["Inductive Errors"].to_numpy()
    grp_err = top_err["Group-Aware Errors"].to_numpy()
    y_l = np.arange(len(labels_l), dtype=float)
    bar_h = 0.34

    ax1.barh(
        y_l - bar_h / 2, ind_err, height=bar_h, color=COLORS["perished"], label="Inductive GES"
    )
    ax1.barh(
        y_l + bar_h / 2,
        grp_err,
        height=bar_h,
        color=COLORS["survived"],
        label="Stage-2 Hierarchical GLMM",
    )
    max_e = float(max(np.max(ind_err), np.max(grp_err), 1))
    for idx, (e1, e2) in enumerate(zip(ind_err, grp_err, strict=True)):
        diff = int(e2 - e1)
        sign_str = f"{diff:+d}" if diff != 0 else "0"
        ax1.text(
            max(e1, e2) + 0.03 * max_e,
            idx,
            f"{int(e1)} → {int(e2)}  ({sign_str})",
            ha="left",
            va="center",
            fontsize=8.3,
            fontweight="semibold" if diff < 0 else "normal",
            color=COLORS["survived"] if diff < 0 else COLORS["muted"],
        )
    ax1.set_yticks(y_l)
    ax1.set_yticklabels(labels_l, color=COLORS["ink"])
    ax1.invert_yaxis()
    ax1.set_xlim(0, max_e * 1.38)
    ax1.set_xlabel("Out-of-fold misclassified passengers")
    ax1.set_title(
        "Subgroup Error Reduction (Stage-1 → Stage-2)", loc="left", pad=24, color=COLORS["slate"]
    )
    ax1.legend(
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.00),
        ncol=2,
        frameon=False,
        fontsize=8.1,
        columnspacing=1.2,
    )
    _style_ax(ax1, grid_axis="x", hide_left=True, hide_bottom=True)

    # Right panel: Mondrian Conformal Prediction singleton vs. {0, 1} ambiguous share
    conf_sorted = conformal_df.sort("Uncertain {0,1}", descending=True)
    strata = conf_sorted["Stratum"].to_list()
    counts = conf_sorted["Count"].to_list()
    singletons = conf_sorted["Singleton Rate"].to_numpy()
    uncertain = conf_sorted["Uncertain {0,1}"].to_numpy()
    covs = conf_sorted["Coverage"].to_numpy()
    y_r = np.arange(len(strata), dtype=float)

    pretty_strata = []
    for st, n in zip(strata, counts, strict=True):
        sex_tok, pc_tok = str(st).split("_")
        pretty_strata.append(f"{SEX_LABELS.get(sex_tok, sex_tok)} · {pc_tok} (n={n})")

    ax2.barh(
        y_r, singletons, height=0.56, color=COLORS["train"], label="Confident singleton {0} or {1}"
    )
    ax2.barh(
        y_r,
        uncertain,
        left=singletons,
        height=0.56,
        color=COLORS["test"],
        alpha=0.78,
        label="Uncertain {0, 1} (abstain)",
    )
    for idx, (s_rate, u_rate, cov) in enumerate(zip(singletons, uncertain, covs, strict=True)):
        if s_rate >= 0.18:
            ax2.text(
                s_rate / 2,
                idx,
                f"{s_rate:.0%}",
                ha="center",
                va="center",
                fontsize=8.2,
                fontweight="semibold",
                color=COLORS["canvas"],
            )
        if u_rate >= 0.14:
            ax2.text(
                s_rate + u_rate / 2,
                idx,
                f"{u_rate:.0%}",
                ha="center",
                va="center",
                fontsize=8.2,
                fontweight="semibold",
                color=COLORS["canvas"],
            )
        ax2.text(
            1.02,
            idx,
            f"cov {cov:.1%}",
            ha="left",
            va="center",
            fontsize=8.1,
            color=COLORS["slate"],
        )

    ax2.set_yticks(y_r)
    ax2.set_yticklabels(pretty_strata, color=COLORS["ink"])
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 1.24)
    ax2.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax2.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax2.set_xlabel(f"Share of passengers (Mondrian target ≥ {1.0 - alpha:.0%} per stratum)")
    ax2.set_title(
        "Mondrian Conformal Prediction Sets (Stage-2)", loc="left", pad=24, color=COLORS["slate"]
    )
    ax2.legend(
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.00),
        ncol=2,
        frameon=False,
        fontsize=8.1,
        columnspacing=1.2,
    )
    _style_ax(ax2, grid_axis="x", hide_left=True, hide_bottom=True)

    _add_header(
        fig,
        "Group Random Effects Cut Family Errors; Conformal Sets Quantify Remaining Ambiguity",
        (
            "Left: OOF error shift from Inductive GES to Stage-2 Hierarchical GLMM · "
            f"Right: Group-conditional conformal uncertainty at {1.0 - alpha:.0%} target coverage"
        ),
    )
    plt.show()
