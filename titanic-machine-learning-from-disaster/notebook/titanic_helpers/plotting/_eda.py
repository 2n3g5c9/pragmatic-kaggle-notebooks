"""Exploratory data analysis and covariate-shift figure builders for the Titanic notebook."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Final

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter, PercentFormatter

from kaggle_style import (
    DASHED_RULE,
    add_figure_header,
    callout_bbox,
    contrast_text_color,
    diverging_cmap,
    halo_bbox,
    line_casing,
    line_handle,
    marker_handle,
    pill_bbox,
    style_ax,
    theme_colors,
    validate_figsize,
)
from titanic_helpers.stats import pairwise_corr

SURVIVAL_LABELS: Final[dict[int, str]] = {0: "Did not survive", 1: "Survived"}
EMBARKED_LABELS: Final[dict[str, str]] = {"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}
SEX_LABELS: Final[dict[str, str]] = {"male": "Male", "female": "Female"}
PCLASS_LABELS: Final[dict[int, str]] = {1: "1st Class", 2: "2nd Class", 3: "3rd Class"}


def _plot_survival_rate_ax(
    ax: Axes,
    dataset: pl.DataFrame,
    feature: str,
    *,
    order: Sequence[Any],
    labels: Mapping[Any, str] | None = None,
    title: str,
    baseline: float | None = None,
    show_ylabel: bool = True,
    show_baseline_tag: bool = False,
) -> float:
    """Plot survival rate bars with 95% bootstrap CI whiskers and sample counts."""
    c = theme_colors()
    valid = dataset.select(feature, "Survived").drop_nulls()
    cats = list(order)
    stats = valid.group_by(feature).agg(
        pl.col("Survived").mean().alias("mean"),
        pl.len().alias("count"),
    )
    means_map = {cat: float(mean) for cat, mean in stats.select(feature, "mean").iter_rows()}
    counts_map = {cat: int(cnt) for cat, cnt in stats.select(feature, "count").iter_rows()}
    resolved_baseline = (
        float(valid.select(pl.col("Survived").mean()).item()) if baseline is None else baseline
    )

    bar_colors = [
        c["teal"] if means_map.get(cat, 0.0) >= resolved_baseline else c["neutral"] for cat in cats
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
        err_kws={"color": c["ink"], "linewidth": 1.55, "alpha": 0.65},
        capsize=0,
        width=bar_width,
        edgecolor=c["canvas"],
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
        resolved_baseline,
        color=c["muted"],
        linestyle=DASHED_RULE,
        linewidth=1.0,
        alpha=0.85,
        zorder=1,
    )

    for idx, cat in enumerate(cats):
        rate = means_map.get(cat, 0.0)
        label_y = min(max(rate, ci_tops.get(idx, rate)) + 0.028, 1.07)
        if resolved_baseline - 0.075 < label_y < resolved_baseline + 0.025:
            label_y = resolved_baseline + 0.032
        ax.text(
            idx,
            label_y,
            f"{rate:.1%}",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold" if rate >= resolved_baseline else "normal",
            color=c["ink"] if rate >= resolved_baseline else c["slate"],
            bbox=halo_bbox(c),
            zorder=5,
        )

    if show_baseline_tag:
        ax.text(
            0.99,
            resolved_baseline + 0.025,
            f"avg {resolved_baseline:.1%}",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="bottom",
            fontsize=7.4,
            color=c["muted"],
            bbox=halo_bbox(c),
            zorder=4,
        )

    tick_labels = [
        f"{labels[cat] if labels and cat in labels else cat}\n(n={counts_map.get(cat, 0):,})"
        for cat in cats
    ]
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(tick_labels)
    ax.set_ylim(0, 1.16)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_xlabel("")
    ax.set_ylabel("Survival rate (95% CI)" if show_ylabel else "")
    ax.set_title(title, loc="left", fontsize=9.8, fontweight="bold", color=c["ink"], pad=9)
    style_ax(ax, grid_axis="y", hide_left=True, hide_bottom=False)
    ax.tick_params(axis="x", length=0)
    return resolved_baseline


def plot_missingness_comparison(
    train_df: pl.DataFrame,
    test_df: pl.DataFrame,
    *,
    figsize: tuple[float, float] = (10.8, 4.1),
) -> Figure:
    """Plot side-by-side missingness bars for features with nulls in Train or Test."""
    c = theme_colors()
    validated_figsize = validate_figsize(figsize)
    feature_cols = [col for col in test_df.columns if col != "PassengerId"]
    incomplete_rows = (
        pl.DataFrame(
            {
                "Feature": feature_cols,
                "Train Nulls": [int(train_df[col].null_count()) for col in feature_cols],
                "Test Nulls": [int(test_df[col].null_count()) for col in feature_cols],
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

    fig, ax = plt.subplots(figsize=validated_figsize, constrained_layout=True)
    try:
        y_pos = np.arange(len(incomplete_rows), dtype=float)
        bar_h = 0.30
        shift = bar_h / 2 + 0.025

        split_bars = [
            (
                -shift,
                incomplete_rows["train_rate"].to_numpy(),
                incomplete_rows["Train Nulls"].to_list(),
                c["primary"],
            ),
            (
                shift,
                incomplete_rows["test_rate"].to_numpy(),
                incomplete_rows["Test Nulls"].to_list(),
                c["amber"],
            ),
        ]
        for offset, rates, counts, color in split_bars:
            ax.barh(y_pos + offset, np.ones_like(rates), height=bar_h, color=c["track"], lw=0)
            ax.barh(y_pos + offset, rates, height=bar_h, color=color, linewidth=0, zorder=3)
            for idx, (rate, count) in enumerate(zip(rates, counts, strict=True)):
                y_bar = float(idx) + offset
                if count > 0 and rate < 0.015:
                    ax.scatter(
                        [max(rate, 0.004)],
                        [y_bar],
                        color=color,
                        s=18,
                        edgecolors=c["canvas"],
                        linewidths=0.6,
                        zorder=4,
                    )
                if rate >= 0.50:
                    ax.text(
                        rate - 0.016,
                        y_bar,
                        f"{rate:.1%} ({count:,})",
                        ha="right",
                        va="center",
                        fontsize=8.3,
                        fontweight="bold",
                        color=contrast_text_color(color, c),
                        zorder=5,
                    )
                else:
                    label_txt = f"{rate:.1%} ({count:,})" if count > 0 else "0%"
                    x_pad = 0.020 if (count > 0 and rate < 0.015) else 0.014
                    ax.text(
                        rate + x_pad,
                        y_bar,
                        label_txt,
                        ha="left",
                        va="center",
                        fontsize=8.3,
                        fontweight="bold" if count > 0 else "normal",
                        color=color if count > 0 else c["muted"],
                        zorder=5,
                    )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(
            incomplete_rows["Feature"].to_list(),
            fontweight="bold",
            color=c["ink"],
        )
        ax.invert_yaxis()
        ax.set_xlim(0.0, 1.0)
        ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.set_xlabel("Share of missing rows")
        style_ax(ax, grid_axis="x", hide_left=True, hide_bottom=False)

        add_figure_header(
            fig,
            "Missingness Profiles Match Closely Across Splits",
            (
                f"Features with missing values in Train (n = {len(train_df):,}) vs. "
                f"Test (n = {len(test_df):,}) · All {n_complete} other features are 100% complete"
            ),
            kicker="Data Quality",
            legend_handles=[
                Patch(facecolor=c["primary"], label=f"Train (n = {len(train_df):,})"),
                Patch(facecolor=c["amber"], label=f"Test (n = {len(test_df):,})"),
            ],
            footer=(
                "Dataset: Kaggle Titanic · Cabin and Age exhibit genuine MNAR signal within strata"
            ),
        )
    except Exception:
        plt.close(fig)
        raise
    return fig


def plot_effect_size_comparison(
    assoc_df: pl.DataFrame,
    n_train: int,
    n_test: int,
    *,
    figsize: tuple[float, float] = (10.8, 5.9),
) -> Figure:
    """Plot a grouped dumbbell comparison of Train vs. Test feature-feature effect sizes."""
    c = theme_colors()
    validated_figsize = validate_figsize(figsize)

    def _sorted_block(metric: str) -> pl.DataFrame:
        return (
            assoc_df.filter(pl.col("Metric") == metric)
            .with_columns(pl.max_horizontal("Train", "Test").alias("_ord"))
            .sort("_ord", descending=True)
        )

    omega_block = _sorted_block("ANOVA omega^2")
    v_block = _sorted_block("Bergsma Cramer's V")

    fig, ax = plt.subplots(figsize=validated_figsize, constrained_layout=True)
    try:
        y_ticks: list[float] = []
        y_labels: list[str] = []
        tr_pts: list[float] = []
        te_pts: list[float] = []

        v_start = float(len(omega_block)) + 1.35
        sep_y = float(len(omega_block)) - 0.15

        section_specs = [
            ("ANOVA ω² · CATEGORICAL → CONTINUOUS (UNBIASED)", omega_block, 0.0),
            (
                "BERGSMA CRAMÉR'S Ṽ · CATEGORICAL ↔ CATEGORICAL (BIAS-CORRECTED)",
                v_block,
                v_start,
            ),
        ]

        ax.axhline(sep_y, color=c["spine"], linestyle=":", linewidth=0.85, zorder=2)

        for sec_title, block, y_start in section_specs:
            ax.text(
                0.0,
                y_start - 0.56,
                sec_title,
                ha="left",
                va="bottom",
                fontsize=7.2,
                fontweight="bold",
                color=c["muted"],
                bbox=halo_bbox(c),
                zorder=5,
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

        # Subtle highlight band behind the strongest conditional-imputation driver
        if y_ticks:
            ax.axhspan(
                y_ticks[0] - 0.36,
                y_ticks[0] + 0.36,
                color=c["surface"],
                alpha=0.95,
                lw=0,
                zorder=0,
            )

        ax.hlines(y_arr, 0.0, 0.425, color=c["grid"], linewidth=0.75, zorder=1)
        ax.hlines(
            y_arr,
            np.minimum(tr_arr, te_arr),
            np.maximum(tr_arr, te_arr),
            color=c["spine"],
            linewidth=2.5,
            zorder=2,
        )
        for vals, color in ((tr_arr, c["primary"]), (te_arr, c["amber"])):
            ax.scatter(
                vals,
                y_arr,
                color=color,
                s=76,
                edgecolors=c["canvas"],
                linewidths=1.3,
                zorder=4,
            )

        for y, tr_v, te_v in zip(y_ticks, tr_pts, te_pts, strict=True):
            gap = abs(tr_v - te_v)
            if gap >= 0.045:
                ax.text(
                    max(tr_v, te_v) + 0.011,
                    y,
                    f"Δ {gap:.2f}",
                    ha="left",
                    va="center",
                    fontsize=7.9,
                    fontweight="bold" if gap >= 0.08 else "normal",
                    color=c["slate"] if gap >= 0.08 else c["muted"],
                    bbox=halo_bbox(c),
                    zorder=5,
                )

        ax.set_yticks(y_ticks)
        ax.set_yticklabels(y_labels, color=c["ink"])
        tick_labels = ax.get_yticklabels()
        if tick_labels:
            tick_labels[0].set_fontweight("bold")
        ax.set_ylim(max(y_ticks) + 0.65, -1.08)
        ax.set_xlim(-0.012, 0.435)
        ax.set_xlabel("Effect size (0 = independent, 1 = perfect association)")
        style_ax(ax, grid_axis="x", hide_left=True, hide_bottom=False)

        add_figure_header(
            fig,
            "Bias-Corrected Feature Associations Hold Steady Across Splits",
            (
                "Finite-sample bias-corrected effect sizes in Train vs. Test · "
                "Strong Pclass → Fare link supports conditional imputation"
            ),
            kicker="Covariate Shift",
            legend_handles=[
                marker_handle(c["primary"], f"Train (n = {n_train:,})", colors=c),
                marker_handle(c["amber"], f"Test (n = {n_test:,})", colors=c),
            ],
            footer=(
                "Δ annotated when |Train \u2212 Test| ≥ 0.045 · "
                "Top row highlighted as imputation anchor"
            ),
        )
    except Exception:
        plt.close(fig)
        raise
    return fig


def plot_numerical_correlations(
    train_df: pl.DataFrame,
    test_df: pl.DataFrame,
    *,
    figsize: tuple[float, float] = (10.8, 5.0),
) -> Figure:
    """Plot matched-scale lower-triangle Pearson correlation heatmaps for Train and Test."""
    c = theme_colors()
    validated_figsize = validate_figsize(figsize)
    cmap = diverging_cmap()
    norm = Normalize(vmin=-0.5, vmax=0.5)

    fig, (ax1, ax2, cax) = plt.subplots(
        1,
        3,
        figsize=validated_figsize,
        gridspec_kw={"width_ratios": [1.0, 1.0, 0.045]},
        constrained_layout=True,
    )
    try:
        train_num_cols = ["Age", "Fare", "Parch", "SibSp", "Survived"]
        test_num_cols = ["Age", "Fare", "Parch", "SibSp"]
        corr_train_lower = (
            pairwise_corr(train_df, train_num_cols).drop("feature").to_numpy()[1:, :-1]
        )
        mask_train = np.triu(np.ones_like(corr_train_lower, dtype=bool), k=1)

        corr_test_padded = np.full((4, 4), np.nan, dtype=float)
        corr_test_padded[:3, :3] = (
            pairwise_corr(test_df, test_num_cols).drop("feature").to_numpy()[1:, :-1]
        )
        mask_test_padded = np.ones((4, 4), dtype=bool)
        mask_test_padded[:3, :3] = np.triu(np.ones((3, 3), dtype=bool), k=1)

        def _draw_lower_triangle(
            ax: Axes,
            mat: np.ndarray,
            mask: np.ndarray,
            xlabels: Sequence[str],
            ylabels: Sequence[str],
            title: str,
            n_rows: int,
        ) -> None:
            nrows, ncols = mat.shape
            gap = 0.045
            ax.set_facecolor(c["canvas"])
            for r in range(nrows):
                for col_i in range(ncols):
                    if mask[r, col_i] or not np.isfinite(mat[r, col_i]):
                        continue
                    val = float(mat[r, col_i])
                    rgba = cmap(norm(val))
                    ax.add_patch(
                        Rectangle(
                            (col_i + gap, r + gap),
                            1.0 - 2 * gap,
                            1.0 - 2 * gap,
                            facecolor=rgba,
                            edgecolor="none",
                            zorder=2,
                        )
                    )
                    ax.text(
                        col_i + 0.5,
                        r + 0.5,
                        f"{val:+.2f}",
                        ha="center",
                        va="center",
                        fontsize=9.6,
                        fontweight="bold",
                        color=contrast_text_color(rgba, c),
                        zorder=3,
                    )
            ax.set_xlim(0.0, float(ncols))
            ax.set_ylim(float(nrows), 0.0)
            ax.set_xticks(np.arange(ncols) + 0.5)
            ax.set_yticks(np.arange(nrows) + 0.5)
            ax.set_xticklabels(xlabels)
            ax.set_yticklabels(ylabels, rotation=0)
            ax.set_box_aspect(1)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.tick_params(axis="both", length=0, colors=c["slate"], labelsize=8.6, pad=6)
            ax.grid(False)
            ax.set_title(title, loc="left", fontsize=9.8, fontweight="bold", color=c["ink"], pad=9)
            ax.set_title(
                f"n = {n_rows:,}",
                loc="right",
                fontsize=8.4,
                fontweight="normal",
                color=c["muted"],
                pad=9,
            )

        _draw_lower_triangle(
            ax1,
            corr_train_lower,
            mask_train,
            train_num_cols[:-1],
            train_num_cols[1:],
            "Train Set",
            len(train_df),
        )
        _draw_lower_triangle(
            ax2,
            corr_test_padded,
            mask_test_padded,
            [*test_num_cols[:-1], ""],
            [*test_num_cols[1:], ""],
            "Test Set",
            len(test_df),
        )
        ax2.add_patch(
            Rectangle(
                (0.06, 3.08),
                2.88,
                0.84,
                facecolor=c["surface"],
                edgecolor=c["grid"],
                linestyle="--",
                linewidth=0.8,
                zorder=2,
            )
        )
        ax2.text(
            1.5,
            3.5,
            "Survived unlabeled in Test",
            ha="center",
            va="center",
            fontsize=8.2,
            style="italic",
            color=c["muted"],
            zorder=3,
        )

        mappable = ScalarMappable(norm=norm, cmap=cmap)
        cbar = fig.colorbar(mappable, cax=cax)
        cbar.set_label("Pearson r", color=c["muted"], fontsize=8.6)
        cax.set_yticks([-0.5, -0.25, 0.0, 0.25, 0.5])
        cax.tick_params(colors=c["slate"], labelsize=8.3, length=0)
        for spine in cax.spines.values():
            spine.set_visible(False)

        add_figure_header(
            fig,
            "Linear Correlations Across Raw Numerical Features",
            "Pairwise Pearson r (lower triangle) · Matched diverging scale across splits",
            kicker="Covariate Shift",
            footer=(
                "Dataset: Kaggle Titanic · "
                "Warm vermilion (\u2212) to teal (+) scale centered at r = 0"
            ),
            extra_top_in=0.06,
        )
    except Exception:
        plt.close(fig)
        raise
    return fig


def plot_age_survival_distribution(
    dataset: pl.DataFrame,
    *,
    figsize: tuple[float, float] = (10.8, 4.7),
) -> Figure:
    """Compare Age kernel densities by survival outcome with child and young-adult callouts."""
    c = theme_colors()
    validated_figsize = validate_figsize(figsize)
    valid = dataset.select("Age", "Survived").drop_nulls()
    perished_vals = valid.filter(pl.col("Survived") == 0)["Age"].to_numpy()
    survived_vals = valid.filter(pl.col("Survived") == 1)["Age"].to_numpy()
    med_perished = float(np.median(perished_vals))
    med_survived = float(np.median(survived_vals))

    fig, ax = plt.subplots(figsize=validated_figsize, constrained_layout=True)
    try:
        ax.axvspan(0, 12, color=c["highlight"], alpha=0.88, lw=0, zorder=0)
        ax.axvline(12, color=c["teal"], linestyle=":", linewidth=1.05, alpha=0.78, zorder=2)

        sns.kdeplot(
            perished_vals,
            ax=ax,
            color=c["slate"],
            fill=True,
            alpha=0.12,
            linewidth=1.9,
            bw_adjust=0.85,
            clip=(0, None),
            zorder=3,
        )
        sns.kdeplot(
            survived_vals,
            ax=ax,
            color=c["teal"],
            fill=True,
            alpha=0.17,
            linewidth=2.2,
            bw_adjust=0.85,
            clip=(0, None),
            zorder=4,
        )
        if ax.lines:
            ax.lines[-1].set_path_effects(line_casing(c, linewidth=3.4, alpha=0.78))

        ax.axvline(
            med_survived,
            color=c["muted"],
            linestyle=DASHED_RULE,
            linewidth=1.0,
            alpha=0.85,
            zorder=2,
        )

        top_y = ax.get_ylim()[1] * 1.24
        ax.set_ylim(0, top_y)
        ax.set_xlim(0, 82)

        child_rate = float(
            valid.filter(pl.col("Age") <= 12).select(pl.col("Survived").mean()).item()
        )
        ya_rate = float(
            valid.filter((pl.col("Age") >= 19) & (pl.col("Age") <= 26))
            .select(pl.col("Survived").mean())
            .item()
        )
        median_note = (
            f"Identical medians · {med_survived:.0f} yr"
            if round(med_perished) == round(med_survived)
            else f"Medians: {med_perished:.0f} vs. {med_survived:.0f} yr"
        )

        ax.text(
            6.0,
            top_y * 0.93,
            f"Children (≤12)\n{child_rate:.1%} survived",
            ha="center",
            va="top",
            fontsize=8.0,
            fontweight="bold",
            color=c["teal"],
            bbox=callout_bbox(c, edge_color=c["teal"]),
            zorder=6,
        )
        ax.annotate(
            median_note,
            xy=(med_survived, top_y * 0.94),
            xytext=(7, 0),
            textcoords="offset points",
            ha="left",
            va="top",
            fontsize=8.0,
            fontweight="bold",
            color=c["slate"],
            bbox=pill_bbox(c),
            zorder=6,
        )
        # Point cleanly to the exact 19-26 perished KDE peak
        peak_x, peak_y = 23.5, top_y / 1.24 * 0.95
        if ax.lines:
            kde_x = np.asarray(ax.lines[0].get_xdata(), dtype=float)
            kde_y = np.asarray(ax.lines[0].get_ydata(), dtype=float)
            win = (kde_x >= 18.0) & (kde_x <= 28.0)
            if np.any(win):
                local_i = int(np.argmax(kde_y[win]))
                peak_x = float(kde_x[win][local_i])
                peak_y = float(kde_y[win][local_i])
        ax.scatter(
            [peak_x],
            [peak_y],
            color=c["slate"],
            s=28,
            edgecolors=c["canvas"],
            linewidths=0.9,
            zorder=5,
        )
        ax.annotate(
            f"Young adults 19\u201326\n{ya_rate:.1%} survived",
            xy=(peak_x, peak_y),
            xytext=(44.5, top_y * 0.72),
            ha="left",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color=c["slate"],
            bbox=callout_bbox(c, edge_color=c["spine"]),
            arrowprops={
                "arrowstyle": "-",
                "color": c["slate"],
                "lw": 0.9,
                "alpha": 0.72,
                "connectionstyle": "arc3,rad=0.10",
            },
            zorder=6,
        )

        ax.set_xlabel("Age (years)")
        ax.set_ylabel("Normalized density")
        style_ax(ax, grid_axis="y", hide_left=True, hide_bottom=False)

        add_figure_header(
            fig,
            "Age Alone Masks a Sharp Child-Survival Advantage",
            (
                "Overlaid kernel densities by survival outcome · "
                "Identical medians hide the ≤12 spike and 19\u201326 dip"
            ),
            kicker="Exploratory Analysis",
            legend_handles=[
                line_handle(c["teal"], f"Survived (n = {len(survived_vals):,})", linewidth=2.2),
                line_handle(
                    c["slate"],
                    f"Did not survive (n = {len(perished_vals):,})",
                    linewidth=2.0,
                ),
            ],
            footer=(
                f"Known-age training passengers (n = {len(valid):,} of {len(dataset):,}) · "
                "Shaded band marks observed children (Age ≤ 12)"
            ),
        )
    except Exception:
        plt.close(fig)
        raise
    return fig


def plot_fare_transformation(
    train_eda: pl.DataFrame,
    *,
    figsize: tuple[float, float] = (11.2, 4.6),
) -> Figure:
    """Compare raw group ticket fare against log1p(FarePerPerson) with skewness callouts."""
    c = theme_colors()
    validated_figsize = validate_figsize(figsize)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=validated_figsize, constrained_layout=True)
    engine = fig.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        engine.set(w_pad=0.12)

    try:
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
                c["primary"],
                c["amber"],
                True,
            ),
            (
                ax2,
                log_fpp,
                log_skew,
                "Log per-person fare, log(1 + Fare / group size)",
                "After · Per-person log fare",
                c["teal"],
                c["teal"],
                False,
            ),
        ]
        for ax, vals, skew, xlabel, title, color, badge_color, is_gbp in fare_panels:
            sns.histplot(
                vals,
                bins=32,
                kde=True,
                stat="density",
                ax=ax,
                color=color,
                alpha=0.22,
                edgecolor=c["canvas"],
                linewidth=0.6,
                line_kws={"linewidth": 2.1, "color": color},
            )
            med = float(np.median(vals.to_numpy()))
            ax.axvline(med, color=color, linestyle=DASHED_RULE, linewidth=1.15, alpha=0.88)
            y_hi = ax.get_ylim()[1] * 1.18
            ax.set_ylim(0, y_hi)
            x_lo, x_hi = ax.get_xlim()
            x_span = max(1e-9, x_hi - x_lo)
            med_str = f"£{med:.2f}" if is_gbp else f"{med:.2f}"
            ax.annotate(
                f"Median {med_str}",
                xy=(med, y_hi * 0.92),
                xytext=(8, 0),
                textcoords="offset points",
                ha="left",
                va="top",
                fontsize=8.1,
                fontweight="bold",
                color=color,
                bbox=pill_bbox(c, facecolor=c["canvas"], edgecolor=color),
                zorder=6,
            )
            if is_gbp:
                ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _pos: f"£{x:,.0f}"))
                max_fare = float(np.nanmax(vals.to_numpy())) if len(vals) > 0 else 0.0
                if max_fare > 200.0:
                    max_row = train_eda.filter(pl.col("Fare") == max_fare).row(0, named=True)
                    tix_str = str(max_row.get("Ticket", ""))
                    grp_sz = int(max_row.get("TicketGroupSize", 1))
                    ax.scatter(
                        [max_fare],
                        [y_hi * 0.02],
                        color=c["amber"],
                        s=34,
                        edgecolors=c["canvas"],
                        linewidths=0.9,
                        zorder=5,
                    )
                    ax.annotate(
                        f"£{max_fare:,.0f} shared booking\n({tix_str} · {grp_sz} travelers)",
                        xy=(max_fare, y_hi * 0.03),
                        xytext=(max_fare - 0.36 * x_span, y_hi * 0.36),
                        ha="center",
                        va="bottom",
                        fontsize=7.9,
                        fontweight="bold",
                        color=c["slate"],
                        bbox=callout_bbox(c, edge_color=c["amber"]),
                        arrowprops={
                            "arrowstyle": "-",
                            "color": c["amber"],
                            "lw": 0.95,
                            "alpha": 0.80,
                            "connectionstyle": "arc3,rad=-0.16",
                        },
                        zorder=6,
                    )
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Density" if is_gbp else "")
            ax.set_title(title, loc="left", fontsize=9.8, fontweight="bold", color=c["ink"], pad=9)
            ax.set_title(
                f"Skew = {skew:.2f}",
                loc="right",
                fontsize=8.3,
                fontweight="bold",
                color=badge_color,
                pad=9,
            )
            style_ax(ax, grid_axis="y", hide_left=True, hide_bottom=False)

        add_figure_header(
            fig,
            "Dividing by Ticket Group Size & Log-Scaling Removes Fare Skew",
            (
                f"Skewness drops from {raw_skew:.2f} to {log_skew:.2f} "
                "while keeping high-fare shared-ticket passengers intact"
            ),
            kicker="Exploratory Analysis",
            footer=(
                f"Dataset: Kaggle Titanic train (n = {len(train_eda):,}) · "
                "Dashed rules mark medians"
            ),
            extra_top_in=0.06,
        )
    except Exception:
        plt.close(fig)
        raise
    return fig


def plot_survival_overview_grid(
    train_eda: pl.DataFrame,
    *,
    figsize: tuple[float, float] = (12.6, 8.3),
) -> Figure:
    """Plot the 2x3 overview of survival rates across key categorical and domain signals."""
    c = theme_colors()
    validated_figsize = validate_figsize(figsize)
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
        (
            "FamilyGroup",
            ["Solo (1)", "Small (2\u20134)", "Large (5+)"],
            None,
            "Family Size Bucket",
        ),
    ]

    fig, axes = plt.subplots(2, 3, figsize=validated_figsize, sharey=True, constrained_layout=True)
    engine = fig.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        engine.set(h_pad=0.18, w_pad=0.10)

    try:
        baseline = float(enriched.select(pl.col("Survived").mean()).item())
        for idx, (ax, (feature, order, labels, title)) in enumerate(
            zip(axes.flat, panel_specs, strict=True)
        ):
            _plot_survival_rate_ax(
                ax,
                enriched,
                feature,
                order=order,
                labels=labels,
                title=title,
                baseline=baseline,
                show_ylabel=(idx % 3 == 0),
                show_baseline_tag=(idx == 5),
            )

        add_figure_header(
            fig,
            "Survival Splits Sharply Along Sex, Class, Title, Cabin & Family Size",
            "Observed survival rates with 95% bootstrap CI whiskers across key domain features",
            kicker="Exploratory Analysis",
            legend_handles=[
                Patch(facecolor=c["teal"], label="At or above avg"),
                Patch(facecolor=c["neutral"], label="Below avg"),
                line_handle(
                    c["muted"],
                    f"Overall avg ({baseline:.1%})",
                    linewidth=1.1,
                    linestyle=DASHED_RULE,
                ),
            ],
            footer=(
                f"Dataset: Kaggle Titanic train (n = {len(train_eda):,}) · "
                "Whiskers show 95% bootstrap CIs"
            ),
            extra_top_in=0.06,
        )
    except Exception:
        plt.close(fig)
        raise
    return fig


def plot_sex_pclass_age_interaction(
    train_df: pl.DataFrame,
    *,
    figsize: tuple[float, float] = (12.4, 7.2),
) -> Figure:
    """Plot 2x3 normalized survival tracks for Sex x Pclass x Age Group."""
    c = theme_colors()
    validated_figsize = validate_figsize(figsize)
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
        2, 3, figsize=validated_figsize, sharex=True, sharey=True, constrained_layout=True
    )
    engine = fig.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        engine.set(h_pad=0.18, w_pad=0.10)

    try:
        x_idx = np.arange(len(age_band_order))
        inside_ink = contrast_text_color(c["teal"], c)

        for r_idx, (sex_val, sex_name) in enumerate([("male", "Male"), ("female", "Female")]):
            for c_idx, (pc_val, pc_name) in enumerate(PCLASS_LABELS.items()):
                ax = axes[r_idx, c_idx]
                perished = np.array(
                    [grid_counts.get((sex_val, pc_val, 0, b), 0) for b in age_band_order],
                    dtype=int,
                )
                survived = np.array(
                    [grid_counts.get((sex_val, pc_val, 1, b), 0) for b in age_band_order],
                    dtype=int,
                )
                totals = perished + survived
                rates = np.where(totals > 0, survived / np.maximum(totals, 1), 0.0)

                for xi, (tot, rate) in enumerate(zip(totals, rates, strict=True)):
                    if tot <= 0:
                        continue
                    is_small = tot < 5
                    ax.bar(
                        [xi],
                        [1.0],
                        width=0.60,
                        color=c["track"],
                        linewidth=0,
                        zorder=1,
                    )
                    ax.bar(
                        [xi],
                        [rate],
                        width=0.60,
                        color=c["teal"],
                        alpha=0.45 if is_small else 1.0,
                        hatch="///" if is_small else None,
                        edgecolor=c["canvas"] if is_small else "none",
                        linewidth=0.4 if is_small else 0.0,
                        zorder=2,
                    )

                ax.axhline(
                    train_surv_rate,
                    color=c["muted"],
                    linestyle=DASHED_RULE,
                    linewidth=0.95,
                    alpha=0.78,
                    zorder=3,
                )

                for xi, (tot, rate) in enumerate(zip(totals, rates, strict=True)):
                    is_small = 0 < tot < 5
                    ax.text(
                        xi,
                        1.035,
                        f"n={tot}*" if is_small else f"n={tot}",
                        ha="center",
                        va="bottom",
                        fontsize=7.7,
                        color=c["muted"] if tot > 0 else c["spine"],
                    )
                    if tot > 0:
                        inside = rate >= 0.25 and not is_small
                        if inside:
                            ax.text(
                                xi,
                                rate - 0.055,
                                f"{rate:.0%}",
                                ha="center",
                                va="top",
                                fontsize=7.8,
                                fontweight="bold",
                                color=inside_ink,
                                zorder=5,
                            )
                        else:
                            out_y = rate - 0.055 if (is_small and rate >= 0.85) else rate + 0.035
                            ax.text(
                                xi,
                                out_y,
                                f"{rate:.0%}",
                                ha="center",
                                va="top" if (is_small and rate >= 0.85) else "bottom",
                                fontsize=7.8,
                                fontweight="bold" if is_small and rate >= 0.85 else "normal",
                                color=c["ink"] if is_small and rate >= 0.85 else c["slate"],
                                bbox={
                                    "boxstyle": "round,pad=0.10",
                                    "facecolor": c["track"],
                                    "edgecolor": "none",
                                    "alpha": 0.88,
                                }
                                if not (is_small and rate >= 0.85)
                                else None,
                                zorder=5,
                            )

                ax.set_xticks(x_idx)
                ax.set_xticklabels(age_band_order)
                ax.set_ylim(0, 1.16)
                ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
                ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
                ax.set_title(
                    f"{sex_name} · {pc_name}",
                    loc="left",
                    fontsize=9.6,
                    fontweight="bold",
                    color=c["ink"],
                    pad=9,
                )
                ax.set_title(
                    f"n = {int(totals.sum()):,}",
                    loc="right",
                    fontsize=8.2,
                    fontweight="normal",
                    color=c["muted"],
                    pad=9,
                )
                if r_idx == 1:
                    ax.set_xlabel("Age group")
                if c_idx == 0:
                    ax.set_ylabel("Survival rate")
                style_ax(ax, grid_axis="y", hide_left=True, hide_bottom=False)
                ax.tick_params(axis="x", length=0)

        add_figure_header(
            fig,
            "Survival Rates Across Sex, Passenger Class, and Age Group",
            "Normalized survival share per stratum · Hatched bars (*) flag tiny subgroups (n < 5)",
            kicker="Exploratory Analysis",
            legend_handles=[
                Patch(facecolor=c["teal"], label=SURVIVAL_LABELS[1]),
                Patch(facecolor=c["track"], label=SURVIVAL_LABELS[0]),
                Patch(
                    facecolor=c["teal"],
                    alpha=0.45,
                    hatch="///",
                    edgecolor=c["canvas"],
                    label="Small sample (n < 5)",
                ),
                line_handle(
                    c["muted"],
                    f"Overall avg ({train_surv_rate:.1%})",
                    linewidth=1.0,
                    linestyle=DASHED_RULE,
                ),
            ],
            footer=(
                f"Dataset: Kaggle Titanic train (n = {len(train_df):,}) · "
                "Dashed rule marks overall survival"
            ),
            extra_top_in=0.06,
        )
    except Exception:
        plt.close(fig)
        raise
    return fig
