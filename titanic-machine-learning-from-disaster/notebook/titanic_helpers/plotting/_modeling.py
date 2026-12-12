"""Model benchmark, feature ablation, and grouped importance figures for Titanic."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

from kaggle_style import (
    DASHED_RULE,
    add_figure_header,
    halo_bbox,
    line_casing,
    marker_handle,
    pill_bbox,
    style_ax,
    theme_colors,
    theme_palette,
    validate_figsize,
)


def _ablation_palette() -> dict[str, str]:
    pal = theme_palette()
    return {
        "Logistic Regression": pal[0],  # primary cobalt
        "Random Forest": pal[1],  # teal
        "XGBoost": pal[2],  # amber
        "Calibrated SVC": pal[3],  # violet
        "CatBoost": pal[5],  # rose
    }


def plot_baseline_cv_comparison(
    baseline_df: pl.DataFrame,
    model_families: Mapping[str, str],
    *,
    figsize: tuple[float, float] = (11.6, 5.7),
) -> Figure:
    """Plot RSKF vs. SGKF accuracy dot-and-interval chart with aligned numeric readouts."""
    c = theme_colors()
    validated_figsize = validate_figsize(figsize)

    names = baseline_df["Model"].to_list()
    rskf_acc = baseline_df["RSKF Acc"].to_numpy().astype(float)
    rskf_sd = baseline_df["RSKF SD"].to_numpy().astype(float)
    sgkf_acc = baseline_df["SGKF Acc"].to_numpy().astype(float)
    has_brier = "RSKF Brier" in baseline_df.columns
    rskf_brier = baseline_df["RSKF Brier"].to_numpy().astype(float) if has_brier else None

    best_rskf = float(np.max(rskf_acc))
    best_sgkf = float(np.max(sgkf_acc))
    best_brier = float(np.min(rskf_brier)) if rskf_brier is not None else None

    fig, (ax_dot, ax_tbl) = plt.subplots(
        1,
        2,
        figsize=validated_figsize,
        sharey=True,
        gridspec_kw={"width_ratios": [2.25, 1.0 if has_brier else 0.72]},
        constrained_layout=True,
    )
    engine = fig.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        engine.set(w_pad=0.06)

    try:
        y_pos = np.arange(len(names), dtype=float)
        display_names = [f"{n}  ·  {model_families.get(n, '')}" for n in names]

        x_min = min(0.785, float(np.min(np.minimum(rskf_acc - rskf_sd, sgkf_acc))) - 0.008)
        x_max = max(0.868, float(np.max(np.maximum(rskf_acc + rskf_sd, sgkf_acc))) + 0.006)

        # Subtle highlight row behind the #1 Brier-ranked model
        if len(names) > 0:
            for ax_row in (ax_dot, ax_tbl):
                ax_row.axhspan(-0.40, 0.40, color=c["highlight"], alpha=0.80, lw=0, zorder=0)

        ax_dot.hlines(y_pos, x_min, x_max, color=c["grid"], linewidth=0.8, zorder=1)
        ax_dot.hlines(
            y_pos,
            rskf_acc - rskf_sd,
            rskf_acc + rskf_sd,
            color=c["primary"],
            linewidth=6.0,
            alpha=0.20,
            capstyle="round",
            zorder=2,
        )
        ax_dot.hlines(
            y_pos,
            np.minimum(rskf_acc, sgkf_acc),
            np.maximum(rskf_acc, sgkf_acc),
            color=c["spine"],
            linewidth=1.7,
            zorder=3,
        )
        ax_dot.scatter(
            rskf_acc,
            y_pos,
            color=c["primary"],
            s=80,
            edgecolors=c["canvas"],
            linewidths=1.3,
            zorder=5,
        )
        ax_dot.scatter(
            sgkf_acc,
            y_pos,
            marker="D",
            color=c["teal"],
            s=54,
            edgecolors=c["canvas"],
            linewidths=1.2,
            zorder=5,
        )

        ax_dot.set_yticks(y_pos)
        ax_dot.set_yticklabels(display_names, color=c["ink"])
        tick_labels = ax_dot.get_yticklabels()
        if tick_labels:
            tick_labels[0].set_fontweight("bold")
        ax_dot.set_ylim(len(names) - 0.35, -1.05)
        ax_dot.set_xlim(x_min, x_max)
        ax_dot.set_xticks([0.79, 0.81, 0.83, 0.85, 0.87])
        ax_dot.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax_dot.set_xlabel("Cross-validation accuracy")
        style_ax(ax_dot, grid_axis="x", hide_left=True, hide_bottom=False)

        # Clean tabular readout panel on the right (zero gridline collision)
        ax_tbl.set_facecolor(c["canvas"])
        ax_tbl.set_xlim(0.0, 1.0)
        for spine in ax_tbl.spines.values():
            spine.set_visible(False)
        ax_tbl.axvline(0.02, color=c["grid"], linewidth=0.95, zorder=1)
        ax_tbl.tick_params(axis="both", which="both", length=0, labelbottom=False, labelleft=False)
        ax_tbl.grid(False)

        col_specs = (
            [
                (0.20, "RSKF", c["primary"]),
                (0.54, "SGKF", c["teal"]),
                (0.86, "BRIER ↓", c["muted"]),
            ]
            if has_brier
            else [
                (0.30, "RSKF", c["primary"]),
                (0.76, "SGKF", c["teal"]),
            ]
        )
        for col_x, label, color in col_specs:
            ax_tbl.text(
                col_x,
                -0.68,
                label,
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color=color,
            )

        for idx in range(len(names)):
            r_val = float(rskf_acc[idx])
            g_val = float(sgkf_acc[idx])
            is_r_best = abs(r_val - best_rskf) < 1e-6
            is_g_best = abs(g_val - best_sgkf) < 1e-6
            ax_tbl.text(
                col_specs[0][0],
                idx,
                f"{r_val:.1%}",
                ha="center",
                va="center",
                fontsize=8.6,
                fontweight="bold" if is_r_best else "normal",
                color=c["primary"] if is_r_best else c["ink"],
            )
            ax_tbl.text(
                col_specs[1][0],
                idx,
                f"{g_val:.1%}",
                ha="center",
                va="center",
                fontsize=8.6,
                fontweight="bold" if is_g_best else "normal",
                color=c["teal"] if is_g_best else c["slate"],
            )
            if rskf_brier is not None and best_brier is not None:
                b_val = float(rskf_brier[idx])
                is_b_best = abs(b_val - best_brier) < 1e-6
                ax_tbl.text(
                    col_specs[2][0],
                    idx,
                    f"{b_val:.4f}",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold" if is_b_best else "normal",
                    color=c["teal"] if is_b_best else c["muted"],
                )

        add_figure_header(
            fig,
            "Five Model Families Span Linear, Kernel, Neural, Tree & Foundation Paradigms",
            (
                "Inductive CV accuracy across 8 models · "
                "TabICL v2 leads unseen TravelGroup generalization (SGKF) & Brier with zero tuning"
            ),
            kicker="Model Benchmark",
            legend_handles=[
                marker_handle(c["primary"], "RSKF (5\u00d75)", colors=c),
                Line2D(
                    [0],
                    [0],
                    color=c["primary"],
                    linewidth=5.0,
                    alpha=0.24,
                    solid_capstyle="round",
                    label="RSKF ±1 SD",
                ),
                marker_handle(
                    c["teal"],
                    "SGKF (unseen TravelGroup)",
                    marker="D",
                    size=5.8,
                    colors=c,
                ),
            ],
            footer=(
                "Rows sorted by 5\u00d75 RSKF Brier score (lower is better) · "
                "Bold colored values mark column leaders"
            ),
        )
    except Exception:
        plt.close(fig)
        raise
    return fig


def plot_ablation_progression(
    ablation_df: pl.DataFrame,
    model_names: Sequence[str],
    *,
    selected_idx: int = 3,
    figsize: tuple[float, float] = (11.2, 5.2),
) -> Figure:
    """Plot feature-ablation progression with 5-model mean and de-overlapped endpoint labels."""
    c = theme_colors()
    validated_figsize = validate_figsize(figsize)
    palette = _ablation_palette()

    fig, ax = plt.subplots(figsize=validated_figsize, constrained_layout=True)
    try:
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
            selected_idx - 0.30,
            selected_idx + 0.30,
            color=c["highlight"],
            alpha=0.82,
            lw=0,
            zorder=0,
        )

        end_points: list[tuple[float, str, str, bool]] = []
        series_matrix: list[np.ndarray] = []
        for m_name in model_names:
            vals = ablation_df[m_name].to_numpy().astype(float)
            series_matrix.append(vals)
            color = palette.get(m_name, c["slate"])
            ax.plot(
                x_steps,
                vals,
                marker="o",
                linewidth=1.95,
                markersize=5.6,
                markeredgecolor=c["canvas"],
                markeredgewidth=1.1,
                color=color,
                solid_joinstyle="round",
                solid_capstyle="round",
                path_effects=line_casing(c, linewidth=3.1, alpha=0.72),
                zorder=3,
            )
            end_points.append((float(vals[-1]), m_name, color, False))

        # Overlay cross-family mean curve so the step-4 optimum is immediately legible
        mean_vals = (
            ablation_df["Mean Acc"].to_numpy().astype(float)
            if "Mean Acc" in ablation_df.columns
            else np.mean(np.vstack(series_matrix), axis=0)
        )
        ax.plot(
            x_steps,
            mean_vals,
            marker="D",
            linestyle=DASHED_RULE,
            linewidth=2.2,
            markersize=5.4,
            markeredgecolor=c["canvas"],
            markeredgewidth=1.1,
            color=c["ink"],
            path_effects=line_casing(c, linewidth=3.4, alpha=0.82),
            zorder=5,
        )
        end_points.append((float(mean_vals[-1]), "5-Model Mean", c["ink"], True))

        # Annotate peak mean lift at selected_idx
        sel_mean = float(mean_vals[selected_idx])
        sel_delta = sel_mean - float(mean_vals[0])
        ax.scatter(
            [float(selected_idx)],
            [sel_mean],
            s=84,
            marker="D",
            facecolors="none",
            edgecolors=c["teal"],
            linewidths=1.4,
            zorder=6,
        )

        end_points.sort(key=lambda item: item[0])
        y_lo_raw = float(min(np.min(np.vstack(series_matrix)), np.min(mean_vals)))
        y_hi_raw = float(max(np.max(np.vstack(series_matrix)), np.max(mean_vals)))
        y_span = max(0.015, y_hi_raw - y_lo_raw)
        min_sep = y_span * 0.088

        adjusted_ys = [pt[0] for pt in end_points]
        for i in range(1, len(adjusted_ys)):
            if adjusted_ys[i] - adjusted_ys[i - 1] < min_sep:
                adjusted_ys[i] = adjusted_ys[i - 1] + min_sep

        for (y_end, m_name, color, is_mean), y_adj in zip(end_points, adjusted_ys, strict=True):
            if abs(y_adj - y_end) > 0.0004:
                ax.plot(
                    [last_x + 0.06, last_x + 0.16],
                    [y_end, y_adj],
                    color=c["spine"],
                    linewidth=0.8,
                    zorder=2,
                )
            ax.text(
                last_x + 0.19,
                y_adj,
                f"{m_name} ({y_end:.1%})",
                ha="left",
                va="center",
                fontsize=8.3,
                fontweight="bold" if is_mean else "normal",
                color=color,
            )

        y_top = max(y_hi_raw, max(adjusted_ys)) + y_span * 0.19
        ax.set_ylim(y_lo_raw - y_span * 0.07, y_top)
        ax.text(
            float(selected_idx),
            y_top - y_span * 0.03,
            f"Selected · Mean {sel_mean:.1%} ({sel_delta:+.1%})",
            ha="center",
            va="top",
            fontsize=7.9,
            fontweight="bold",
            color=c["teal"],
            bbox=pill_bbox(c, facecolor=c["canvas"], edgecolor=c["teal"]),
            zorder=6,
        )

        ax.set_xlim(-0.24, last_x + 1.55)
        ax.set_xticks(x_steps)
        ax.set_xticklabels(step_tick_labels[: len(x_steps)])
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
        ax.set_ylabel("Mean 5\u00d75 RSKF accuracy")
        style_ax(ax, grid_axis="y", hide_left=True, hide_bottom=False)
        ax.tick_params(axis="x", length=0)

        add_figure_header(
            fig,
            "Compact Domain Features Lift Mean Accuracy Across Model Families",
            (
                "Leakage-free 5\u00d75 RSKF accuracy across feature blocks · "
                "Sparse Deck/TicketPrefix dummies erode mean CV"
            ),
            kicker="Feature Ablation",
            footer=(
                "Dashed dark curve tracks the 5-model mean · "
                "Compact engineered set selected via Bayesian correlated t-test"
            ),
        )
    except Exception:
        plt.close(fig)
        raise
    return fig


def plot_block_importance(
    imp_df: pl.DataFrame,
    *,
    figsize: tuple[float, float] = (11.8, 4.7),
) -> Figure:
    """Plot Block/Grouped OOF Permutation Importance alongside LOCO refit Brier impact."""
    c = theme_colors()
    validated_figsize = validate_figsize(figsize)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=validated_figsize, sharey=True, constrained_layout=True
    )
    engine = fig.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        engine.set(w_pad=0.14)

    try:
        y_pos = np.arange(len(imp_df), dtype=float)
        blocks = imp_df["Feature Block"].to_list()
        perm_brier = imp_df["Block Perm ΔBrier"].to_numpy().astype(float)
        perm_sd = imp_df["Perm SD"].to_numpy().astype(float)
        loco_brier = imp_df["LOCO ΔBrier"].to_numpy().astype(float)

        panel_specs = (
            (
                ax1,
                perm_brier,
                perm_sd,
                "OOF Brier increase when block jointly permuted",
                "Joint Block Permutation",
                "±1 SD · preserves collinearity",
                c["primary"],
            ),
            (
                ax2,
                loco_brier,
                None,
                "OOF Brier increase when block dropped & refit",
                "LOCO Refit Importance",
                "unique conditional value",
                c["teal"],
            ),
        )

        for ax, vals, sds, xlabel, title, badge, accent in panel_specs:
            hi = float(np.max(vals + (sds if sds is not None else 0.0)))
            lo = min(-0.002, float(np.min(vals - (sds if sds is not None else 0.0))) - 0.002)
            span = max(hi - lo, 0.02)
            ax.hlines(y_pos, lo, hi + 0.25 * span, color=c["grid"], linewidth=0.75, zorder=1)
            ax.axvline(0.0, color=c["slate"], linewidth=0.9, alpha=0.72, zorder=2)

            for idx, val in enumerate(vals):
                if val > 0.001:
                    pt_color = accent
                    txt_color = c["ink"]
                    txt_weight = "bold"
                elif val < -0.0005:
                    pt_color = c["danger"]
                    txt_color = c["danger"]
                    txt_weight = "bold"
                else:
                    pt_color = c["neutral"]
                    txt_color = c["muted"]
                    txt_weight = "normal"

                if sds is not None:
                    sd = float(sds[idx])
                    ax.hlines(
                        idx,
                        val - sd,
                        val + sd,
                        color=pt_color,
                        linewidth=5.6,
                        alpha=0.22,
                        capstyle="round",
                        zorder=2,
                    )
                ax.hlines(idx, 0.0, val, color=pt_color, linewidth=2.2, zorder=3)
                ax.scatter(
                    val,
                    idx,
                    color=pt_color,
                    s=76,
                    edgecolors=c["canvas"],
                    linewidths=1.25,
                    zorder=5,
                )
                x_txt = max(val + (float(sds[idx]) if sds is not None else 0.0), 0.0) + 0.028 * span
                ax.text(
                    x_txt,
                    idx,
                    f"{val:+.4f}",
                    ha="left",
                    va="center",
                    fontsize=8.3,
                    fontweight=txt_weight,
                    color=txt_color,
                    bbox=halo_bbox(c),
                    zorder=6,
                )

            ax.set_xlim(lo, hi + 0.27 * span)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.set_xlabel(xlabel)
            ax.set_title(title, loc="left", fontsize=9.8, fontweight="bold", color=c["ink"], pad=9)
            ax.set_title(
                badge,
                loc="right",
                fontsize=8.0,
                fontweight="normal",
                color=c["muted"],
                pad=9,
            )
            style_ax(ax, grid_axis="x", hide_left=True, hide_bottom=False)

        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(blocks, color=c["ink"], fontweight="bold")
        ax1.invert_yaxis()

        add_figure_header(
            fig,
            "Grouped Feature Importance Without Off-Manifold Extrapolation",
            (
                "Correlated raw inputs (e.g. Sex + Name/Title) evaluated jointly as domain blocks "
                "via OOF Brier increase (higher = more important)"
            ),
            kicker="Interpretability",
            footer=(
                "Left: 10\u00d7 joint permutations on Repeat-0 held-out folds (GES) · "
                "Right: 5-fold refit drop (LR + XGB + CatBoost)"
            ),
            extra_top_in=0.06,
        )
    except Exception:
        plt.close(fig)
        raise
    return fig
