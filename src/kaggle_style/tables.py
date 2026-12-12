"""Inline-styled HTML tables for Polars DataFrames sharing the editorial theme tokens."""

from __future__ import annotations

import html
import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Final, Literal

import polars as pl

from kaggle_style._theme import (
    DARK_THEME_COLORS,
    THEME_COLORS,
    ThemeName,
    get_active_theme,
    theme_colors,
    validate_theme,
)

type TableAlign = Literal["left", "right", "center"]

_TABLE_FONT_STACK: Final[str] = (
    "-apple-system,BlinkMacSystemFont,'SF Pro Text','Inter','Helvetica Neue',"
    "'Segoe UI',Helvetica,Arial,sans-serif"
)

FAMILY_BADGE_STYLES: Final[dict[str, tuple[str, str]]] = {
    "Foundation": (THEME_COLORS["highlight"], THEME_COLORS["teal"]),
    "Tree": (THEME_COLORS["primary_soft"], THEME_COLORS["primary"]),
    "Neural": (THEME_COLORS["amber_soft"], THEME_COLORS["amber"]),
    "Kernel": ("#F3E8FF", THEME_COLORS["violet"]),
    "Linear": (THEME_COLORS["track"], THEME_COLORS["slate"]),
}

_DARK_FAMILY_BADGE_STYLES: Final[dict[str, tuple[str, str]]] = {
    "Foundation": (DARK_THEME_COLORS["highlight"], DARK_THEME_COLORS["teal"]),
    "Tree": (DARK_THEME_COLORS["primary_soft"], DARK_THEME_COLORS["primary"]),
    "Neural": (DARK_THEME_COLORS["amber_soft"], DARK_THEME_COLORS["amber"]),
    "Kernel": ("#2E1E4A", DARK_THEME_COLORS["violet"]),
    "Linear": (DARK_THEME_COLORS["track"], DARK_THEME_COLORS["slate"]),
}


def family_badge_styles(theme: ThemeName | None = None) -> dict[str, tuple[str, str]]:
    """Return ``(background, foreground)`` badge color pairs for ML model families."""
    resolved = get_active_theme() if theme is None else validate_theme(theme)
    return dict(_DARK_FAMILY_BADGE_STYLES if resolved == "dark" else FAMILY_BADGE_STYLES)


def _format_cell_value(
    value: Any,
    dtype: pl.DataType,
    formatter: str | Callable[[Any], str] | None,
) -> tuple[str, bool]:
    """Return ``(formatted_text, is_missing)`` for a single table cell."""
    if value is None:
        return ("—", True)
    if isinstance(value, float) and not math.isfinite(value):
        return ("—", True)
    if formatter is not None:
        if callable(formatter):
            return (str(formatter(value)), False)
        return (formatter.format(value), False)
    if isinstance(value, bool):
        return ("Yes" if value else "No", False)
    if isinstance(value, datetime):
        return (f"{value:%Y-%m-%d %H:%M:%S}", False)
    if dtype.is_integer():
        return (f"{int(value):,}", False)
    if dtype.is_float():
        return (f"{float(value):,.3f}", False)
    return (str(value), False)


@dataclass(frozen=True)
class HtmlTable:
    """Polars DataFrame wrapper that renders as an inline-styled HTML table in notebooks."""

    frame: pl.DataFrame
    title: str | None = None
    subtitle: str | None = None
    kicker: str | None = None
    footer: str | None = None
    column_labels: Mapping[str, str] = field(default_factory=dict)
    formats: Mapping[str, str | Callable[[Any], str]] = field(default_factory=dict)
    align: Mapping[str, TableAlign] = field(default_factory=dict)
    highlight_rows: tuple[int, ...] = ()
    badge_columns: Mapping[str, Mapping[str, tuple[str, str]]] = field(default_factory=dict)
    wrap_columns: frozenset[str] = frozenset()
    key_column: str | None = None
    theme: ThemeName | None = None

    def _column_alignment(self, col: str) -> TableAlign:
        if col in self.align:
            return self.align[col]
        if col in self.badge_columns:
            return "center"
        if self.frame.schema[col].is_numeric():
            return "right"
        return "left"

    def to_html(self) -> str:
        """Render the table as inline-styled HTML compatible with JupyterLab and GitHub."""
        resolved_theme = get_active_theme() if self.theme is None else validate_theme(self.theme)
        c = theme_colors(resolved_theme)

        header_parts: list[str] = []
        if self.kicker:
            header_parts.append(
                f"<div style='display:flex;align-items:center;gap:6px;margin-bottom:3px'>"
                f"<span style='display:inline-block;width:14px;height:2px;"
                f"background:{c['danger']};vertical-align:middle'></span>"
                f"<span style='font-size:10px;font-weight:700;letter-spacing:0.06em;"
                f"color:{c['muted']};text-transform:uppercase'>"
                f"{html.escape(self.kicker)}</span></div>"
            )
        if self.title:
            header_parts.append(
                f"<div style='font-size:14px;font-weight:700;color:{c['ink']};"
                f"line-height:1.3;margin-bottom:2px'>{html.escape(self.title)}</div>"
            )
        if self.subtitle:
            header_parts.append(
                f"<div style='font-size:12px;color:{c['muted']};"
                f"line-height:1.35;margin-bottom:8px'>{html.escape(self.subtitle)}</div>"
            )

        cols = self.frame.columns
        alignments = {col: self._column_alignment(col) for col in cols}
        thead_cells = [
            f"<th align='{alignments[col]}' style='text-align:{alignments[col]};"
            f"padding:7px 11px;font-size:11.5px;font-weight:600;color:{c['slate']};"
            f"white-space:nowrap'>{html.escape(self.column_labels.get(col, col))}</th>"
            for col in cols
        ]
        thead_html = (
            f"<thead><tr style='background:{c['surface']};"
            f"border-bottom:2px solid {c['spine']}'>"
            f"{''.join(thead_cells)}</tr></thead>"
        )

        highlight_set = set(self.highlight_rows)
        body_rows: list[str] = []
        if self.frame.is_empty():
            colspan = max(1, len(cols))
            body_rows.append(
                f"<tr><td colspan='{colspan}' style='padding:10px 11px;"
                f"color:{c['muted']};font-style:italic'>No records to display.</td></tr>"
            )
        else:
            for row_idx, row_vals in enumerate(self.frame.iter_rows()):
                is_hl = row_idx in highlight_set
                if is_hl:
                    row_bg = c["highlight"]
                elif row_idx % 2 == 1:
                    row_bg = c["surface"]
                else:
                    row_bg = c["canvas"]
                row_weight = "600" if is_hl else "400"
                row_cells: list[str] = []
                for col, val in zip(cols, row_vals, strict=True):
                    col_align = alignments[col]
                    text, is_missing = _format_cell_value(
                        val,
                        self.frame.schema[col],
                        self.formats.get(col),
                    )
                    is_key = self.key_column is not None and col == self.key_column
                    is_wrap = col in self.wrap_columns
                    ws_style = (
                        "white-space:normal;min-width:200px;max-width:520px;word-break:break-word"
                        if is_wrap
                        else "white-space:nowrap"
                    )
                    text_color = c["muted"] if is_missing else (c["slate"] if is_key else c["ink"])
                    cell_weight = "600" if (is_key or is_hl) else row_weight

                    raw_key = "" if val is None else str(val).strip()
                    badge_map = self.badge_columns.get(col)
                    if (
                        badge_map is not None
                        and resolved_theme == "dark"
                        and badge_map == FAMILY_BADGE_STYLES
                    ):
                        badge_map = _DARK_FAMILY_BADGE_STYLES
                    if badge_map is not None and raw_key in badge_map:
                        bg_color, fg_color = badge_map[raw_key]
                        inner_html = (
                            f"<span style='display:inline-block;padding:1px 8px;"
                            f"border-radius:999px;font-size:11px;font-weight:600;"
                            f"background:{bg_color};color:{fg_color}'>"
                            f"{html.escape(text)}</span>"
                        )
                    else:
                        inner_html = html.escape(text)

                    tag = "th" if is_key else "td"
                    row_cells.append(
                        f"<{tag} align='{col_align}' style='text-align:{col_align};"
                        f"padding:7px 11px;font-weight:{cell_weight};color:{text_color};"
                        f"{ws_style}'>{inner_html}</{tag}>"
                    )
                grid_color = c["grid"]
                body_rows.append(
                    f"<tr style='background:{row_bg};border-bottom:1px solid {grid_color}'>"
                    f"{''.join(row_cells)}</tr>"
                )

        footer_html = (
            f"<div style='margin-top:7px;font-size:11px;color:{c['muted']}'>"
            f"{html.escape(self.footer)}</div>"
            if self.footer
            else ""
        )

        min_width = "100%" if len(cols) >= 7 else "460px"
        return (
            f"<div style='margin:8px 0 14px 0;padding:12px 14px;border-radius:8px;"
            f"background:{c['canvas']};border:1px solid {c['grid']};"
            f"font-family:{_TABLE_FONT_STACK};color:{c['ink']};"
            f"max-width:100%;overflow-x:auto'>"
            f"{''.join(header_parts)}"
            f"<table style='border-collapse:collapse;min-width:{min_width};"
            f"font-size:12.5px;line-height:1.45;font-variant-numeric:tabular-nums'>"
            f"{thead_html}<tbody>{''.join(body_rows)}</tbody></table>"
            f"{footer_html}</div>"
        )

    def _repr_html_(self) -> str:
        return self.to_html()

    def __repr__(self) -> str:
        prefix = f"{self.title}\n" if self.title else ""
        return f"{prefix}{self.frame!r}"


def render_table(
    frame: pl.DataFrame,
    *,
    title: str | None = None,
    subtitle: str | None = None,
    kicker: str | None = None,
    footer: str | None = None,
    column_labels: Mapping[str, str] | None = None,
    formats: Mapping[str, str | Callable[[Any], str]] | None = None,
    align: Mapping[str, TableAlign] | None = None,
    highlight_rows: Sequence[int] | None = None,
    badge_columns: Mapping[str, Mapping[str, tuple[str, str]]] | None = None,
    wrap_columns: Collection[str] | None = None,
    key_column: str | None = None,
    theme: ThemeName | None = None,
) -> HtmlTable:
    """Wrap a Polars DataFrame as an inline-styled HTML table for notebook display."""
    if theme is not None:
        validate_theme(theme)
    return HtmlTable(
        frame=frame,
        title=title,
        subtitle=subtitle,
        kicker=kicker,
        footer=footer,
        column_labels=dict(column_labels) if column_labels else {},
        formats=dict(formats) if formats else {},
        align=dict(align) if align else {},
        highlight_rows=tuple(highlight_rows) if highlight_rows else (),
        badge_columns={k: dict(v) for k, v in badge_columns.items()} if badge_columns else {},
        wrap_columns=frozenset(wrap_columns) if wrap_columns else frozenset(),
        key_column=key_column,
        theme=theme,
    )
