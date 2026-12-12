"""Out-of-fold calibration, threshold, error-reduction, and Mondrian conformal figures."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import accuracy_score, confusion_matrix

from kaggle_style import (
    DASHED_RULE,
    add_figure_header,
    callout_bbox,
    contrast_text_color,
    get_active_theme,
    halo_bbox,
    line_casing,
    marker_handle,
    resolve_mono_font,
    style_ax,
    theme_colors,
    validate_figsize,
)
from titanic_helpers.plotting._eda import SEX_LABELS
from titanic_helpers.stats import corp_brier_decomposition


def _clean_age_bucket(raw: str) -> str:
    return raw.replace("Child (<=12)", "Child ≤12").replace("<=", "≤")


def _plot_confusion_panel(ax: Axes, y_true: np.ndarray, oof_pred: np.ndarray, acc: float) -> None:
    c = theme_colors()
    cm = confusion_matrix(y_true, oof_pred)
    cm_norm = cm / cm.sum(axis=1, keepdims=True)

    is_dark = get_active_theme() == "dark"
    hit_cmap = LinearSegmentedColormap.from_list(
        "cm_hits",
        [c["surface"], "#155952", "#1BA092"] if is_dark else [c["surface"], "#84D3C3", c["teal"]],
    )
    err_cmap = LinearSegmentedColormap.from_list(
        "cm_errs",
        [c["surface"], "#7A3026", c["danger"]]
        if is_dark
        else [c["surface"], "#F4B4A6", c["danger"]],
    )
    norm = Normalize(vmin=0.0, vmax=1.0)

    ax.set_facecolor(c["canvas"])
    gap = 0.032
    for row in range(2):
        for col in range(2):
            val = float(cm_norm[row, col])
            is_diag = row == col
            rgba = hit_cmap(norm(val)) if is_diag else err_cmap(norm(min(val * 1.15, 0.85)))
            ax.add_patch(
                Rectangle(
                    (col + gap, row + gap),
                    1.0 - 2 * gap,
                    1.0 - 2 * gap,
                    facecolor=rgba,
                    edgecolor="none",
                    zorder=2,
                )
            )
            ax.text(
                col + 0.5,
                row + 0.5,
                f"{cm[row, col]}\n({val:.1%})",
                ha="center",
                va="center",
                fontsize=10.0,
                fontweight="bold",
                color=contrast_text_color(rgba, c),
                zorder=3,
            )

    ax.set_xlim(0.0, 2.0)
    ax.set_ylim(2.0, 0.0)
    ax.set_xticks([0.5, 1.5])
    ax.set_yticks([0.5, 1.5])
    ax.set_xticklabels(["Predicted\nPerished", "Predicted\nSurvived"])
    ax.set_yticklabels(["Actual\nPerished", "Actual\nSurvived"], rotation=0)
    ax.set_box_aspect(1)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis="both", length=0, colors=c["slate"], labelsize=8.5, pad=6)
    ax.grid(False)
    ax.set_title(
        "Confusion Matrix", loc="left", fontsize=9.8, fontweight="bold", color=c["ink"], pad=9
    )
    ax.set_title(
        f"Acc = {acc:.1%}",
        loc="right",
        fontsize=8.5,
        fontweight="bold",
        color=c["teal"],
        pad=9,
    )


def _plot_corp_calibration_panel(
    ax: Axes,
    y_true: np.ndarray,
    oof_prob: np.ndarray,
    *,
    baseline_oof_prob: np.ndarray | None = None,
) -> tuple[float, float, float, float]:
    c = theme_colors()
    corp = corp_brier_decomposition(y_true, oof_prob)
    diag = np.linspace(0.0, 1.0, 50)
    ax.fill_between(
        diag,
        np.clip(diag - 0.05, 0.0, 1.0),
        np.clip(diag + 0.05, 0.0, 1.0),
        color=c["track"],
        alpha=0.90,
        zorder=0,
    )
    ax.plot([0, 1], [0, 1], linestyle=DASHED_RULE, color=c["muted"], linewidth=1.0, zorder=1)

    hist_counts, hist_edges = np.histogram(oof_prob, bins=16, range=(0.0, 1.0))
    hist_heights = 0.14 * (hist_counts / max(int(hist_counts.max()), 1))
    ax.bar(
        hist_edges[:-1],
        hist_heights,
        width=np.diff(hist_edges) * 0.86,
        align="edge",
        color=c["primary"],
        alpha=0.20,
        linewidth=0,
        zorder=2,
    )

    if baseline_oof_prob is not None:
        base_corp = corp_brier_decomposition(y_true, baseline_oof_prob)
        ax.plot(
            base_corp.p_sorted,
            base_corp.p_iso,
            linewidth=1.35,
            linestyle=DASHED_RULE,
            color=c["neutral"],
            alpha=0.82,
            zorder=3,
        )

    ax.plot(
        corp.p_sorted,
        corp.p_iso,
        linewidth=2.2,
        color=c["primary"],
        path_effects=line_casing(c, linewidth=3.4, alpha=0.78),
        zorder=4,
    )
    ax.text(
        0.04,
        0.955,
        (
            f"Brier  {corp.brier:.4f}\n"
            f"DSC    {corp.dsc:.4f} (↑)\n"
            f"MCB    {corp.mcb:.4f} (↓)\n"
            f"Spieg. p = {corp.spiegelhalter_p:.2f}"
        ),
        ha="left",
        va="top",
        fontsize=7.9,
        fontweight="normal",
        color=c["ink"],
        family=resolve_mono_font(),
        bbox=callout_bbox(c, facecolor=c["surface"], edge_color=c["spine"]),
        zorder=6,
    )
    ax.text(
        0.96,
        0.16,
        "Prediction density",
        ha="right",
        va="bottom",
        fontsize=7.5,
        color=c["muted"],
        bbox=halo_bbox(c),
        zorder=5,
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_box_aspect(1)
    ax.set_xlabel("Predicted survival prob.")
    ax.set_ylabel("PAV isotonic event freq.")
    ax.set_title(
        "CORP Reliability Diagram",
        loc="left",
        fontsize=9.8,
        fontweight="bold",
        color=c["ink"],
        pad=9,
    )
    ax.set_title(
        f"p = {corp.spiegelhalter_p:.2f}",
        loc="right",
        fontsize=8.3,
        fontweight="bold",
        color=c["teal"] if corp.spiegelhalter_p >= 0.05 else c["amber"],
        pad=9,
    )
    style_ax(ax, grid_axis="both", hide_left=False, hide_bottom=False)
    return corp.brier, corp.dsc, corp.mcb, corp.spiegelhalter_p


def _plot_threshold_panel(
    ax: Axes,
    thresholds: np.ndarray,
    thresh_accs: np.ndarray,
    acc_at_half: float,
    best_t: float,
    best_acc: float,
    *,
    baseline_thresh_accs: np.ndarray | None = None,
) -> None:
    c = theme_colors()
    min_curve = float(np.min(thresh_accs))
    max_curve = float(np.max(thresh_accs))
    if baseline_thresh_accs is not None:
        min_curve = min(min_curve, float(np.min(baseline_thresh_accs)))
        max_curve = max(max_curve, float(np.max(baseline_thresh_accs)))
    span = max(0.015, max_curve - min_curve)
    y_floor = min_curve - 0.16 * span
    y_ceil = max_curve + 0.24 * span

    ax.fill_between(
        thresholds, y_floor, thresh_accs, color=c["teal"], alpha=0.085, linewidth=0, zorder=1
    )
    if baseline_thresh_accs is not None:
        ax.plot(
            thresholds,
            baseline_thresh_accs,
            color=c["neutral"],
            linestyle=DASHED_RULE,
            linewidth=1.35,
            alpha=0.80,
            zorder=2,
        )
    ax.plot(
        thresholds,
        thresh_accs,
        color=c["teal"],
        linewidth=2.1,
        solid_joinstyle="round",
        zorder=3,
    )
    ax.axvline(0.5, color=c["muted"], linestyle=DASHED_RULE, linewidth=1.0, zorder=2)
    ax.axhline(acc_at_half, color=c["spine"], linestyle=":", linewidth=0.85, alpha=0.85, zorder=2)

    for tx, ty, color in ((0.5, acc_at_half, c["primary"]), (best_t, best_acc, c["amber"])):
        ax.scatter(
            [tx],
            [ty],
            color=color,
            s=56,
            edgecolors=c["canvas"],
            linewidths=1.25,
            zorder=5,
        )

    ax.annotate(
        f"Default t = 0.50\n{acc_at_half:.1%} acc",
        xy=(0.5, acc_at_half),
        xytext=(0.482, y_floor + 0.08 * (y_ceil - y_floor)),
        ha="right",
        va="bottom",
        fontsize=7.9,
        fontweight="bold",
        color=c["primary"],
        bbox=callout_bbox(c, edge_color=c["primary"]),
        arrowprops={
            "arrowstyle": "-",
            "color": c["primary"],
            "lw": 0.9,
            "alpha": 0.78,
        },
        zorder=6,
    )

    peak_on_right = best_t >= 0.57
    ax.annotate(
        f"Sample peak\nt = {best_t:.2f} ({best_acc:.1%})",
        xy=(best_t, best_acc),
        xytext=(0.685 if not peak_on_right else 0.535, y_ceil - 0.04 * (y_ceil - y_floor)),
        ha="right" if not peak_on_right else "center",
        va="top",
        fontsize=7.9,
        fontweight="bold",
        color=c["amber"],
        bbox=callout_bbox(c, edge_color=c["amber"]),
        arrowprops={
            "arrowstyle": "-",
            "color": c["amber"],
            "lw": 0.9,
            "alpha": 0.82,
        },
        zorder=6,
    )

    ax.set_ylim(y_floor, y_ceil)
    ax.set_xlim(0.29, 0.71)
    ax.set_box_aspect(1)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("OOF accuracy")
    ax.set_title(
        "Threshold Sensitivity", loc="left", fontsize=9.8, fontweight="bold", color=c["ink"], pad=9
    )
    ax.set_title(
        f"t = 0.50 → {acc_at_half:.1%}",
        loc="right",
        fontsize=8.3,
        fontweight="bold",
        color=c["primary"],
        pad=9,
    )
    style_ax(ax, grid_axis="both", hide_left=False, hide_bottom=False)


def plot_oof_diagnostics(
    y_true: np.ndarray,
    oof_prob: np.ndarray,
    oof_pred: np.ndarray,
    *,
    title_subject: str = "Stage-1 Inductive GES Ensemble",
    baseline_oof_prob: np.ndarray | None = None,
    baseline_label: str = "Stage-1 GES",
    figsize: tuple[float, float] = (13.8, 5.2),
) -> Figure:
    """Plot 3-panel OOF diagnostics: Confusion Matrix, CORP Reliability, Threshold Sensitivity."""
    validated_figsize = validate_figsize(figsize)
    thresholds = np.linspace(0.30, 0.70, 81)
    thresh_accs = np.array(
        [accuracy_score(y_true, (oof_prob >= t).astype(int)) for t in thresholds]
    )
    baseline_thresh_accs = (
        np.array([accuracy_score(y_true, (baseline_oof_prob >= t).astype(int)) for t in thresholds])
        if baseline_oof_prob is not None
        else None
    )
    best_idx = int(np.argmax(thresh_accs))
    best_t = float(thresholds[best_idx])
    best_acc = float(thresh_accs[best_idx])
    acc_at_half = float(accuracy_score(y_true, oof_pred))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=validated_figsize, constrained_layout=True)
    engine = fig.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        engine.set(w_pad=0.14)

    try:
        _plot_confusion_panel(ax1, y_true, oof_pred, acc_at_half)
        brier_val, dsc_val, mcb_val, sp_p = _plot_corp_calibration_panel(
            ax2, y_true, oof_prob, baseline_oof_prob=baseline_oof_prob
        )
        _plot_threshold_panel(
            ax3,
            thresholds,
            thresh_accs,
            acc_at_half,
            best_t,
            best_acc,
            baseline_thresh_accs=baseline_thresh_accs,
        )

        ghost_note = (
            f" · Dashed gray overlay shows {baseline_label}"
            if baseline_oof_prob is not None
            else ""
        )
        add_figure_header(
            fig,
            f"Out-of-Fold Diagnostics: {title_subject}",
            (
                f"CORP Brier = {brier_val:.4f} (DSC = {dsc_val:.4f}, MCB = {mcb_val:.4f}, "
                f"Spiegelhalter p = {sp_p:.2f}) · Keeping calibrated t = 0.50{ghost_note}"
            ),
            kicker="OOF Diagnostics",
            footer=(
                f"Pooled OOF predictions (n = {len(y_true):,}) · "
                "Shaded diagonal corridor marks ±5 pp calibration band"
            ),
            extra_top_in=0.18,
        )
    except Exception:
        plt.close(fig)
        raise
    return fig


def plot_subgroup_uncertainty_and_gains(
    delta_df: pl.DataFrame,
    conformal_df: pl.DataFrame,
    *,
    alpha: float = 0.10,
    figsize: tuple[float, float] = (13.2, 5.5),
) -> Figure:
    """Plot Stage-1 -> Stage-2 subgroup error reduction beside Mondrian conformal uncertainty."""
    c = theme_colors()
    validated_figsize = validate_figsize(figsize)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=validated_figsize, constrained_layout=True)
    engine = fig.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        engine.set(w_pad=0.18)

    try:
        # Left panel: directional dumbbell showing Stage-1 -> Stage-2 OOF error reduction
        top_err = delta_df.head(6)
        labels_l = [
            f"{SEX_LABELS.get(str(s), s)} · P{pc} · {_clean_age_bucket(str(ab))}"
            for s, pc, ab in top_err.select("Sex", "Pclass", "AgeBucket").iter_rows()
        ]
        ind_err = top_err["Inductive Errors"].to_numpy().astype(float)
        grp_err = top_err["Group-Aware Errors"].to_numpy().astype(float)
        y_l = np.arange(len(labels_l), dtype=float)
        max_e = float(max(np.max(ind_err), np.max(grp_err), 1.0))

        ax1.hlines(y_l, 0.0, max_e * 1.44, color=c["grid"], linewidth=0.8, zorder=1)

        for idx, (e1, e2) in enumerate(zip(ind_err, grp_err, strict=True)):
            diff = int(e2 - e1)
            accent = c["teal"] if diff < 0 else (c["danger"] if diff > 0 else c["muted"])
            if abs(diff) >= 2:
                ax1.annotate(
                    "",
                    xy=(e2, idx),
                    xytext=(e1, idx),
                    arrowprops={
                        "arrowstyle": "-|>,head_length=0.45,head_width=0.25",
                        "color": accent,
                        "lw": 2.4,
                        "shrinkA": 4.5,
                        "shrinkB": 5.5,
                    },
                    zorder=3,
                )
            ax1.scatter(
                [e1],
                [idx],
                color=c["canvas"],
                edgecolors=c["neutral"],
                linewidths=1.8,
                s=66,
                zorder=4,
            )
            ax1.scatter(
                [e2],
                [idx],
                color=accent,
                edgecolors=c["canvas"],
                linewidths=1.3,
                s=84,
                zorder=5,
            )
            sign_str = f"{diff:+d}" if diff != 0 else "0"
            ax1.text(
                max(e1, e2) + 0.045 * max_e,
                idx,
                f"{int(e1)} → {int(e2)} ({sign_str})",
                ha="left",
                va="center",
                fontsize=8.3,
                fontweight="bold" if diff != 0 else "normal",
                color=accent,
                bbox=halo_bbox(c),
                zorder=6,
            )

        ax1.set_yticks(y_l)
        ax1.set_yticklabels(labels_l, color=c["ink"])
        ax1.set_ylim(len(labels_l) - 0.35, -0.75)
        ax1.set_xlim(-max_e * 0.04, max_e * 1.44)
        ax1.set_xlabel("Out-of-fold misclassified passengers")
        ax1.set_title(
            "Subgroup Error Shift (Stage-1 → Stage-2)",
            loc="left",
            fontsize=9.8,
            fontweight="bold",
            color=c["ink"],
            pad=26,
        )
        ax1.legend(
            handles=[
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    linestyle="None",
                    markersize=6.2,
                    markerfacecolor=c["canvas"],
                    markeredgecolor=c["neutral"],
                    markeredgewidth=1.6,
                    label="Stage-1 Inductive GES",
                ),
                marker_handle(c["teal"], "Stage-2 GLMM (fewer errors)", colors=c),
                marker_handle(c["danger"], "+1 error", colors=c),
            ],
            loc="lower left",
            bbox_to_anchor=(-0.02, 1.00),
            ncol=3,
            frameon=False,
            fontsize=7.9,
            columnspacing=1.0,
            handletextpad=0.35,
            labelcolor=c["slate"],
        )
        style_ax(ax1, grid_axis="x", hide_left=True, hide_bottom=False)

        # Right panel: Mondrian Conformal Prediction singleton vs. {0, 1} ambiguous share
        conf_sorted = conformal_df.sort("Uncertain {0,1}", descending=True)
        strata = conf_sorted["Stratum"].to_list()
        counts = conf_sorted["Count"].to_list()
        singletons = conf_sorted["Singleton Rate"].to_numpy().astype(float)
        uncertain = conf_sorted["Uncertain {0,1}"].to_numpy().astype(float)
        covs = conf_sorted["Coverage"].to_numpy().astype(float)
        y_r = np.arange(len(strata), dtype=float)
        target_cov = 1.0 - alpha

        pretty_strata = []
        for st, n in zip(strata, counts, strict=True):
            sex_tok, pc_tok = str(st).split("_")
            pretty_strata.append(f"{SEX_LABELS.get(sex_tok, sex_tok)} · {pc_tok} (n={n})")

        ax2.barh(
            y_r,
            singletons,
            height=0.56,
            color=c["primary"],
            edgecolor=c["canvas"],
            linewidth=0.8,
            zorder=2,
        )
        ax2.barh(
            y_r,
            uncertain,
            left=singletons,
            height=0.56,
            color=c["amber"],
            alpha=0.88,
            edgecolor=c["canvas"],
            linewidth=0.8,
            zorder=2,
        )
        ax2.text(
            1.12,
            -0.55,
            "OOF COV.",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
            color=c["muted"],
        )

        primary_ink = contrast_text_color(c["primary"], c)
        amber_ink = contrast_text_color(c["amber"], c)
        for idx, (s_rate, u_rate, cov) in enumerate(zip(singletons, uncertain, covs, strict=True)):
            if s_rate >= 0.18:
                ax2.text(
                    s_rate / 2,
                    idx,
                    f"{s_rate:.0%}",
                    ha="center",
                    va="center",
                    fontsize=8.2,
                    fontweight="bold",
                    color=primary_ink,
                    zorder=4,
                )
            if u_rate >= 0.14:
                ax2.text(
                    s_rate + u_rate / 2,
                    idx,
                    f"{u_rate:.0%}",
                    ha="center",
                    va="center",
                    fontsize=8.2,
                    fontweight="bold",
                    color=amber_ink,
                    zorder=4,
                )
            meets_target = cov >= target_cov
            ax2.text(
                1.12,
                idx,
                f"{cov:.1%}",
                ha="center",
                va="center",
                fontsize=8.3,
                fontweight="bold" if meets_target else "normal",
                color=c["teal"] if meets_target else c["slate"],
                zorder=4,
            )

        ax2.set_yticks(y_r)
        ax2.set_yticklabels(pretty_strata, color=c["ink"])
        ax2.set_ylim(len(strata) - 0.35, -0.75)
        ax2.set_xlim(0.0, 1.24)
        ax2.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
        ax2.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax2.set_xlabel(f"Share of passengers (Mondrian target ≥ {target_cov:.0%} per stratum)")
        ax2.set_title(
            "Mondrian Conformal Prediction Sets (Stage-2)",
            loc="left",
            fontsize=9.8,
            fontweight="bold",
            color=c["ink"],
            pad=26,
        )
        ax2.legend(
            handles=[
                Patch(facecolor=c["primary"], label="Confident singleton {0} or {1}"),
                Patch(facecolor=c["amber"], alpha=0.88, label="Uncertain {0, 1} (abstain)"),
            ],
            loc="lower left",
            bbox_to_anchor=(-0.02, 1.00),
            ncol=2,
            frameon=False,
            fontsize=7.9,
            columnspacing=1.1,
            labelcolor=c["slate"],
        )
        style_ax(ax2, grid_axis="x", hide_left=True, hide_bottom=False)

        total_n = int(conformal_df["Count"].sum())
        add_figure_header(
            fig,
            "Group Random Effects Cut Family Errors; Conformal Sets Quantify Ambiguity",
            (
                "Left: OOF error shift from Stage-1 GES to Stage-2 Hierarchical GLMM · "
                f"Right: Group-conditional conformal sets at {target_cov:.0%} target coverage"
            ),
            kicker="Error Analysis & UQ",
            footer=(
                f"Pooled OOF predictions (n = {total_n:,}) · "
                f"Mondrian calibration stratified by Sex \u00d7 Pclass (\u03b1 = {alpha:g})"
            ),
            extra_top_in=0.06,
        )
    except Exception:
        plt.close(fig)
        raise
    return fig
