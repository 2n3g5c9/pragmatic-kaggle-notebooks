"""Statistical association and schema-profiling helpers for the Titanic notebook."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl
from scipy.stats import chi2_contingency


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


def summarize_dataset_schema(train_df: pl.DataFrame, test_df: pl.DataFrame) -> pl.DataFrame:
    """Build a compact Train-vs-Test schema and distribution profile table."""
    n_train = len(train_df)
    n_test = len(test_df)
    rows: list[dict[str, str | int]] = []

    for col in train_df.columns:
        tr_series = train_df[col]
        tr_nulls = int(tr_series.null_count())
        tr_missing = f"{tr_nulls} ({tr_nulls / n_train:.1%})" if tr_nulls else "0"

        if col in test_df.columns:
            te_nulls = int(test_df[col].null_count())
            te_missing = f"{te_nulls} ({te_nulls / n_test:.1%})" if te_nulls else "0"
        else:
            te_missing = "target"

        non_null = tr_series.drop_nulls()
        if tr_series.dtype.is_numeric():
            arr = non_null.to_numpy().astype(float)
            med = float(np.median(arr))
            lo = float(np.min(arr))
            hi = float(np.max(arr))
            if tr_series.dtype.is_integer():
                summary = f"med {med:g}  [{lo:g}..{hi:g}]"
            else:
                summary = f"med {med:.2f}  [{lo:.2f}..{hi:.2f}]"
        else:
            top = non_null.value_counts(sort=True).row(0)
            top_count = int(top[1])
            if top_count == 1:
                summary = "all unique"
            else:
                top_val = str(top[0])
                if len(top_val) > 22:
                    top_val = f"{top_val[:21]}…"
                summary = f"top '{top_val}' ({top_count})"

        rows.append(
            {
                "Column": col,
                "Type": str(tr_series.dtype),
                "Train Missing": tr_missing,
                "Test Missing": te_missing,
                "Unique (Train)": int(non_null.n_unique()),
                "Train Summary": summary,
            }
        )

    return pl.DataFrame(rows)
