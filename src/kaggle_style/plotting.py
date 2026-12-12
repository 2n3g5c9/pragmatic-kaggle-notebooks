"""Matplotlib theme configuration, axes chrome, colormaps, and annotation primitives."""

from __future__ import annotations

import math
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from functools import lru_cache
from typing import Any, Final, cast

import matplotlib.font_manager as fm
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.typing import ColorType, LineStyleType

from kaggle_style._theme import (
    ThemeName,
    get_active_theme,
    set_active_theme,
    theme_colors,
    theme_palette,
    validate_theme,
)

_PREFERRED_SANS_FONTS: Final[tuple[str, ...]] = (
    "Inter",
    "IBM Plex Sans",
    "Helvetica Neue",
    "Arial",
    "Liberation Sans",
    "DejaVu Sans",
)

_PREFERRED_MONO_FONTS: Final[tuple[str, ...]] = (
    "JetBrains Mono",
    "IBM Plex Mono",
    "SF Mono",
    "Menlo",
    "DejaVu Sans Mono",
)

DASHED_RULE: Final[tuple[int, tuple[float, float]]] = (0, (3.5, 2.5))


@lru_cache(maxsize=1)
def _resolve_font_stack() -> tuple[str, ...]:
    """Build an installed sans-serif fallback stack with zero missing-glyph warnings."""
    installed = {font.name for font in fm.fontManager.ttflist}
    stack = [name for name in _PREFERRED_SANS_FONTS if name in installed]
    if "DejaVu Sans" not in stack:
        stack.append("DejaVu Sans")
    return tuple(stack)


@lru_cache(maxsize=1)
def resolve_mono_font() -> str:
    """Return the first installed monospace font family for tabular callouts."""
    installed = {font.name for font in fm.fontManager.ttflist}
    for name in _PREFERRED_MONO_FONTS:
        if name in installed:
            return name
    return "DejaVu Sans Mono"


def _build_plot_rc(theme: ThemeName = "light") -> dict[str, Any]:
    c = theme_colors(theme)
    pal = theme_palette(theme)
    fonts = list(_resolve_font_stack())
    return {
        "figure.facecolor": c["canvas"],
        "axes.facecolor": c["canvas"],
        "figure.dpi": 150,
        "savefig.dpi": 240,
        "savefig.facecolor": c["canvas"],
        "savefig.edgecolor": c["canvas"],
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.22,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "figure.figsize": (11.2, 4.5),
        "font.family": fonts,
        "font.sans-serif": fonts,
        "mathtext.fontset": "dejavusans",
        "mathtext.default": "regular",
        "axes.unicode_minus": True,
        "text.color": c["ink"],
        "axes.labelcolor": c["muted"],
        "axes.titlecolor": c["ink"],
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.titlepad": 9,
        "axes.labelsize": 8.8,
        "axes.labelweight": "normal",
        "axes.labelpad": 8,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "xtick.color": c["slate"],
        "ytick.color": c["slate"],
        "xtick.major.size": 3.5,
        "xtick.major.width": 0.65,
        "ytick.major.size": 0,
        "xtick.minor.size": 0,
        "ytick.minor.size": 0,
        "xtick.major.pad": 5,
        "ytick.major.pad": 6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": c["spine"],
        "axes.linewidth": 0.72,
        "axes.axisbelow": True,
        "axes.prop_cycle": cycler(color=list(pal)),
        "grid.color": c["grid"],
        "grid.linewidth": 0.65,
        "grid.alpha": 1.0,
        "legend.frameon": False,
        "legend.fontsize": 8.3,
        "legend.title_fontsize": 8.3,
    }


PLOT_RC: Final[dict[str, Any]] = _build_plot_rc("light")


def apply_theme(theme: ThemeName = "light") -> None:
    """Apply the editorial Matplotlib style configuration for ``'light'`` or ``'dark'``."""
    resolved = validate_theme(theme)
    set_active_theme(resolved)
    plt.style.use(_build_plot_rc(resolved))


@contextmanager
def plot_theme(theme: ThemeName) -> Generator[None]:
    """Temporarily render figures using the specified ``'light'`` or ``'dark'`` theme."""
    resolved = validate_theme(theme)
    previous = set_active_theme(resolved)
    try:
        with plt.rc_context(cast(Any, _build_plot_rc(resolved))):
            yield
    finally:
        set_active_theme(previous)


def validate_figsize(figsize: tuple[float, float]) -> tuple[float, float]:
    """Validate that ``figsize`` is a pair of positive finite numbers."""
    if not isinstance(figsize, tuple) or len(figsize) != 2:
        msg = f"figsize must be a 2-tuple of (width, height), got {figsize!r}"
        raise ValueError(msg)
    width, height = figsize
    for dim in (width, height):
        if (
            isinstance(dim, bool)
            or not isinstance(dim, int | float)
            or not math.isfinite(dim)
            or dim <= 0.0
        ):
            msg = f"figsize dimensions must be finite numbers > 0, got {figsize!r}"
            raise ValueError(msg)
    return (float(width), float(height))


def halo_bbox(colors: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Return a subtle canvas-matched text halo that prevents grid/rule collisions."""
    c = theme_colors() if colors is None else colors
    return {
        "boxstyle": "round,pad=0.15",
        "facecolor": c["canvas"],
        "edgecolor": "none",
        "alpha": 0.90,
    }


def callout_bbox(
    colors: Mapping[str, str] | None = None,
    *,
    edge_color: str | None = None,
    facecolor: str | None = None,
) -> dict[str, Any]:
    """Return a crisp rounded callout container style for key chart annotations."""
    c = theme_colors() if colors is None else colors
    return {
        "boxstyle": "round,pad=0.30",
        "facecolor": facecolor or c["canvas"],
        "edgecolor": edge_color or c["spine"],
        "linewidth": 0.75,
        "alpha": 0.96,
    }


def pill_bbox(
    colors: Mapping[str, str] | None = None,
    *,
    facecolor: str | None = None,
    edgecolor: str | None = None,
) -> dict[str, Any]:
    """Return a subtle surface pill container style for zone headers and tags."""
    c = theme_colors() if colors is None else colors
    return {
        "boxstyle": "round,pad=0.22",
        "facecolor": facecolor or c["surface"],
        "edgecolor": edgecolor or c["grid"],
        "linewidth": 0.65,
        "alpha": 0.96,
    }


def line_casing(
    colors: Mapping[str, str] | None = None,
    *,
    linewidth: float = 3.2,
    alpha: float = 0.78,
) -> list[pe.AbstractPathEffect]:
    """Return a canvas-colored stroke casing so crossing curves remain distinct."""
    c = theme_colors() if colors is None else colors
    return [pe.Stroke(linewidth=linewidth, foreground=c["canvas"], alpha=alpha), pe.Normal()]


def marker_handle(
    color: str,
    label: str,
    *,
    marker: str = "o",
    size: float = 6.6,
    colors: Mapping[str, str] | None = None,
) -> Line2D:
    """Create a legend handle for a scatter marker with canvas edge halo."""
    c = theme_colors() if colors is None else colors
    return Line2D(
        [0],
        [0],
        marker=marker,
        linestyle="None",
        markersize=size,
        markerfacecolor=color,
        markeredgecolor=c["canvas"],
        markeredgewidth=0.95,
        label=label,
    )


def line_handle(
    color: str,
    label: str,
    *,
    linewidth: float = 2.0,
    linestyle: LineStyleType = "-",
) -> Line2D:
    """Create a legend handle for a plotted line."""
    return Line2D([0], [0], color=color, linewidth=linewidth, linestyle=linestyle, label=label)


def diverging_cmap(theme: ThemeName | None = None) -> LinearSegmentedColormap:
    """Return a warm vermilion-to-teal diverging colormap adapted to light or dark mode."""
    resolved = get_active_theme() if theme is None else validate_theme(theme)
    if resolved == "dark":
        stops = ["#F06246", "#8F382B", "#151A22", "#165E57", "#2DD4BF"]
    else:
        stops = ["#D63E23", "#F09B88", "#F8F7F4", "#84D3C3", "#0E8A72"]
    return LinearSegmentedColormap.from_list(f"editorial_diverging_{resolved}", stops)


def sequential_cmap(theme: ThemeName | None = None) -> LinearSegmentedColormap:
    """Return a warm-surface-to-cobalt sequential colormap adapted to light or dark mode."""
    resolved = get_active_theme() if theme is None else validate_theme(theme)
    if resolved == "dark":
        stops = ["#151A22", "#1B2E4B", "#26539C", "#3B82F6", "#58A6FF"]
    else:
        stops = ["#F8F7F4", "#E4EEFD", "#8BB5F8", "#3B82F6", "#1D5FD6"]
    return LinearSegmentedColormap.from_list(f"editorial_sequential_{resolved}", stops)


def contrast_text_color(
    rgba: ColorType,
    colors: Mapping[str, str] | None = None,
) -> str:
    """Choose high-contrast dark or light ink against a hex or RGBA fill via WCAG luminance."""
    c = theme_colors() if colors is None else colors
    r, g, b, _ = to_rgba(rgba)

    def _linearize(channel: float) -> float:
        return channel / 12.92 if channel <= 0.03928 else ((channel + 0.055) / 1.055) ** 2.4

    luminance = 0.2126 * _linearize(r) + 0.7152 * _linearize(g) + 0.0722 * _linearize(b)
    if luminance >= 0.36:
        return "#151513"
    return "#F2F0EB" if c.get("canvas") == "#0D1117" else "#FFFFFF"


def style_ax(
    ax: Axes,
    *,
    grid_axis: str | None = "y",
    hide_left: bool = False,
    hide_bottom: bool = False,
) -> Axes:
    """Apply editorial spine, micro-tick, and hairline grid styling to an Axes."""
    c = theme_colors()
    ax.set_facecolor(c["canvas"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(not hide_left)
    ax.spines["bottom"].set_visible(not hide_bottom)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(c["spine"])
        ax.spines[side].set_linewidth(0.72)
    ax.tick_params(
        axis="x",
        which="major",
        length=0 if hide_bottom else 3.5,
        width=0.65,
        color=c["spine"],
        labelcolor=c["slate"],
        labelsize=8.4,
        pad=5,
    )
    ax.tick_params(
        axis="y",
        which="major",
        length=0,
        labelcolor=c["slate"],
        labelsize=8.4,
        pad=6,
    )
    ax.tick_params(axis="both", which="minor", length=0)
    ax.xaxis.label.set_color(c["muted"])
    ax.yaxis.label.set_color(c["muted"])
    ax.xaxis.label.set_fontsize(8.6)
    ax.yaxis.label.set_fontsize(8.6)
    ax.set_axisbelow(True)
    ax.grid(False, which="both")
    if grid_axis in ("x", "y", "both"):
        ax.grid(
            axis=grid_axis,
            which="major",
            color=c["grid"],
            linewidth=0.65,
            alpha=1.0,
        )
    return ax


def add_figure_header(
    fig: Figure,
    title: str,
    subtitle: str | None = None,
    *,
    kicker: str | None = None,
    legend_handles: Sequence[Artist] | None = None,
    legend_ncol: int | None = None,
    footer: str | None = None,
    left: float = 0.012,
    extra_top_in: float = 0.0,
) -> None:
    """Reserve a uniform inch-scaled header band with optional kicker, legend, and footer."""
    c = theme_colors()
    fig.patch.set_facecolor(c["canvas"])
    fig_w, fig_h = fig.get_size_inches()
    handles = list(legend_handles) if legend_handles else []
    has_leg = bool(handles)
    resolved_ncol = legend_ncol if legend_ncol is not None else max(1, len(handles))
    legend_rows = math.ceil(len(handles) / resolved_ncol) if has_leg else 0

    kicker_in = 0.22 if kicker else 0.0
    header_in = (
        0.52
        + kicker_in
        + (0.26 if subtitle else 0.0)
        + (0.12 + 0.24 * legend_rows if has_leg else 0.0)
        + extra_top_in
    )
    footer_in = 0.24 if footer else 0.0
    body_bottom = min(0.18, footer_in / fig_h)
    body_top = max(0.50, 1.0 - header_in / fig_h)

    engine = fig.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        engine.set(rect=(0.0, body_bottom, 1.0, body_top))

    cursor_y = 1.0 - 0.035 / fig_h

    if kicker:
        bar_w = 0.16 / fig_w
        bar_h = 0.022 / fig_h
        fig.patches.append(
            Rectangle(
                (left, cursor_y - 0.078 / fig_h),
                bar_w,
                bar_h,
                transform=fig.transFigure,
                facecolor=c["danger"],
                edgecolor="none",
                zorder=5,
            )
        )
        fig.text(
            left + bar_w + 0.065 / fig_w,
            cursor_y,
            kicker.upper(),
            ha="left",
            va="top",
            fontsize=7.3,
            fontweight="bold",
            color=c["muted"],
        )
        cursor_y -= kicker_in / fig_h

    fig.text(
        left,
        cursor_y,
        title,
        ha="left",
        va="top",
        fontsize=12.8,
        fontweight="bold",
        color=c["ink"],
    )
    cursor_y -= 0.285 / fig_h

    if subtitle:
        fig.text(
            left,
            cursor_y,
            subtitle,
            ha="left",
            va="top",
            fontsize=8.9,
            fontweight="normal",
            color=c["muted"],
        )
        cursor_y -= 0.23 / fig_h

    if has_leg:
        fig.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(left - 0.004, cursor_y),
            ncol=resolved_ncol,
            frameon=False,
            handlelength=1.45,
            handletextpad=0.5,
            columnspacing=1.55,
            labelspacing=0.42,
            borderaxespad=0.0,
            fontsize=8.3,
            labelcolor=c["slate"],
        )

    if footer:
        fig.text(
            left,
            0.014,
            footer,
            ha="left",
            va="bottom",
            fontsize=7.6,
            color=c["muted"],
        )
