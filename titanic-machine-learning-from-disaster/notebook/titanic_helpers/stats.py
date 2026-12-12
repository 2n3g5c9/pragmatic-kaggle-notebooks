"""Statistical association, calibration, conformal UQ, and evaluation helpers for Titanic."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import chi2_contingency, norm
from scipy.stats import t as student_t
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold


@dataclass(frozen=True)
class CorpDecomposition:
    """Exact CORP Brier decomposition (Dimitriadis et al., PNAS 2021) + Spiegelhalter test."""

    brier: float
    unc: float
    dsc: float
    mcb: float
    spiegelhalter_z: float
    spiegelhalter_p: float
    p_sorted: np.ndarray
    p_iso: np.ndarray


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
    """Compute Bergsma (2013) bias-corrected Cramer's V (0..1) for categorical pairs."""
    valid = dataset.select(col_a, col_b).drop_nulls()
    rows = sorted(valid[col_a].unique().to_list())
    cols = sorted(valid[col_b].unique().to_list())
    counts = {
        (r, c): int(cnt)
        for r, c, cnt in valid.group_by(col_a, col_b).len().select(col_a, col_b, "len").iter_rows()
    }
    table = np.array([[counts.get((r, c), 0) for c in cols] for r in rows], dtype=float)
    n = float(table.sum())
    r_dim, k_dim = table.shape
    if n <= 1.0 or min(r_dim, k_dim) <= 1:
        return 0.0
    chi2 = float(chi2_contingency(table, correction=False).statistic)
    phi2_corr = max(0.0, (chi2 / n) - ((k_dim - 1) * (r_dim - 1)) / (n - 1.0))
    r_corr = r_dim - ((r_dim - 1) ** 2) / (n - 1.0)
    k_corr = k_dim - ((k_dim - 1) ** 2) / (n - 1.0)
    denom = min(r_corr - 1.0, k_corr - 1.0)
    return float(np.sqrt(phi2_corr / denom)) if denom > 0.0 else 0.0


def omega_squared(dataset: pl.DataFrame, group_col: str, value_col: str) -> float:
    """Compute approximately unbiased one-way ANOVA effect size (omega-squared)."""
    valid = dataset.select(group_col, value_col).drop_nulls()
    n = len(valid)
    grand_mean = float(valid.select(pl.col(value_col).mean()).item())
    ss_total = float(valid.select(((pl.col(value_col) - grand_mean) ** 2).sum()).item())
    if ss_total == 0.0 or n <= 2:
        return 0.0
    group_stats = valid.group_by(group_col).agg(
        pl.len().alias("n"),
        pl.col(value_col).mean().alias("mu"),
    )
    k = len(group_stats)
    if n <= k or k <= 1:
        return 0.0
    ss_between = float(
        group_stats.select((pl.col("n") * (pl.col("mu") - grand_mean) ** 2).sum()).item()
    )
    ms_within = max(0.0, (ss_total - ss_between) / (n - k))
    denom = ss_total + ms_within
    if denom <= 0.0:
        return 0.0
    return max(0.0, (ss_between - (k - 1) * ms_within) / denom)


def bayesian_correlated_ttest(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    *,
    n_splits: int = 5,
    rope: float = 0.005,
) -> dict[str, float]:
    """Benavoli et al. (JMLR 2017) Bayesian correlated t-test for repeated k-fold CV."""
    diffs = np.asarray(scores_a, dtype=float) - np.asarray(scores_b, dtype=float)
    m = len(diffs)
    mean_diff = float(np.mean(diffs))
    if m < 2:
        return {
            "mean_diff": mean_diff,
            "corr_se": 0.0,
            "p_a_better": float(mean_diff > rope),
            "p_rope": float(abs(mean_diff) <= rope),
            "p_b_better": float(mean_diff < -rope),
        }

    rho = 1.0 / max(n_splits - 1, 1)
    var_d = float(np.var(diffs, ddof=1))
    corr_se = float(np.sqrt((1.0 / m + rho) * var_d))
    if corr_se <= 1e-12:
        return {
            "mean_diff": mean_diff,
            "corr_se": 0.0,
            "p_a_better": float(mean_diff > rope),
            "p_rope": float(abs(mean_diff) <= rope),
            "p_b_better": float(mean_diff < -rope),
        }

    df = m - 1
    p_left = float(student_t.cdf(-rope, df=df, loc=mean_diff, scale=corr_se))
    p_upper_rope = float(student_t.cdf(rope, df=df, loc=mean_diff, scale=corr_se))
    return {
        "mean_diff": mean_diff,
        "corr_se": corr_se,
        "p_a_better": 1.0 - p_upper_rope,
        "p_rope": p_upper_rope - p_left,
        "p_b_better": p_left,
    }


def corp_brier_decomposition(y_true: np.ndarray, y_prob: np.ndarray) -> CorpDecomposition:
    """Compute PAV isotonic CORP Brier decomposition (UNC - DSC + MCB) and Spiegelhalter z-test."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    order = np.argsort(p)
    p_sorted = p[order]
    y_sorted = y[order]

    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    p_iso_sorted = np.asarray(iso.fit_transform(p_sorted, y_sorted), dtype=float)

    brier = float(brier_score_loss(y_sorted, p_sorted))
    brier_iso = float(brier_score_loss(y_sorted, p_iso_sorted))
    y_bar = float(np.mean(y_sorted))
    unc = y_bar * (1.0 - y_bar)
    dsc = max(0.0, unc - brier_iso)
    mcb = max(0.0, brier - brier_iso)

    expected_brier = float(np.mean(p * (1.0 - p)))
    var_brier = float(np.sum(((1.0 - 2.0 * p) ** 2) * p * (1.0 - p))) / (len(p) ** 2)
    z_stat = (brier - expected_brier) / np.sqrt(var_brier) if var_brier > 0.0 else 0.0
    p_val = float(2.0 * norm.sf(abs(z_stat)))

    return CorpDecomposition(
        brier=brier,
        unc=unc,
        dsc=dsc,
        mcb=mcb,
        spiegelhalter_z=float(z_stat),
        spiegelhalter_p=p_val,
        p_sorted=p_sorted,
        p_iso=p_iso_sorted,
    )


def greedy_ensemble_weights(
    oof_probs: np.ndarray,
    y_true: np.ndarray,
    *,
    n_iters: int = 50,
) -> np.ndarray:
    """Caruana Greedy Ensemble Selection (GES) minimizing Brier score on inner OOF probabilities."""
    probs = np.asarray(oof_probs, dtype=float)
    y = np.asarray(y_true, dtype=float)
    n_models = probs.shape[1]
    counts = np.zeros(n_models, dtype=float)
    running_sum = np.zeros(len(y), dtype=float)

    for step in range(1, n_iters + 1):
        candidates = (running_sum[:, None] + probs) / float(step)
        losses = np.mean((y[:, None] - candidates) ** 2, axis=0)
        best_j = int(np.argmin(losses))
        counts[best_j] += 1.0
        running_sum += probs[:, best_j]

    return counts / counts.sum()


def mondrian_conformal_oof(
    y_true: np.ndarray,
    oof_prob: np.ndarray,
    groups: Sequence[str] | np.ndarray,
    *,
    alpha: float = 0.10,
    n_splits: int = 5,
    random_state: int = 0,
) -> tuple[pl.DataFrame, np.ndarray, np.ndarray, dict[str, float]]:
    """Cross-validated non-empty Mondrian conformal prediction sets stratified by group."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(oof_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    g_arr = np.asarray(groups, dtype=str)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    in_set_0 = np.zeros(len(y), dtype=bool)
    in_set_1 = np.zeros(len(y), dtype=bool)

    for cal_idx, eval_idx in skf.split(np.zeros(len(y)), y):
        s_cal = np.where(y[cal_idx] == 1, 1.0 - p[cal_idx], p[cal_idx])
        g_cal = g_arr[cal_idx]
        q_map: dict[str, float] = {}
        for grp in np.unique(g_cal):
            sg = s_cal[g_cal == grp]
            n_g = len(sg)
            level = min(float(np.ceil((n_g + 1) * (1.0 - alpha)) / n_g), 1.0)
            q_map[str(grp)] = float(np.quantile(sg, level, method="higher"))

        fallback_q = float(
            np.quantile(s_cal, min((len(s_cal) + 1) * (1.0 - alpha) / len(s_cal), 1.0))
        )
        for idx in eval_idx:
            q = q_map.get(str(g_arr[idx]), fallback_q)
            c0 = p[idx] <= q
            c1 = (1.0 - p[idx]) <= q
            if not c0 and not c1:
                # Non-empty conformal fallback to the argmax label
                c1 = p[idx] >= 0.5
                c0 = not c1
            in_set_0[idx] = c0
            in_set_1[idx] = c1

    # Full-OOF Mondrian quantiles for scoring unseen test passengers
    s_all = np.where(y == 1, 1.0 - p, p)
    full_q_map: dict[str, float] = {}
    for grp in np.unique(g_arr):
        sg = s_all[g_arr == grp]
        n_g = len(sg)
        level = min(float(np.ceil((n_g + 1) * (1.0 - alpha)) / n_g), 1.0)
        full_q_map[str(grp)] = float(np.quantile(sg, level, method="higher"))

    covered = np.where(y == 1, in_set_1, in_set_0)
    set_sizes = in_set_0.astype(int) + in_set_1.astype(int)

    rows: list[dict[str, Any]] = []
    for grp in sorted(np.unique(g_arr).tolist()):
        mask = g_arr == grp
        rows.append(
            {
                "Stratum": str(grp),
                "Count": int(mask.sum()),
                "Coverage": round(float(covered[mask].mean()), 3),
                "Singleton Rate": round(float((set_sizes[mask] == 1).mean()), 3),
                "Uncertain {0,1}": round(float((set_sizes[mask] == 2).mean()), 3),
                "Quantile q": round(full_q_map[str(grp)], 3),
            }
        )
    summary_df = pl.DataFrame(rows)
    return summary_df, set_sizes, covered, full_q_map


def _summarize_column(non_null: pl.Series) -> str:
    if len(non_null) == 0:
        return "all null"

    if non_null.dtype.is_numeric():
        med_val: Any = non_null.median()
        lo_val: Any = non_null.min()
        hi_val: Any = non_null.max()
        med, lo, hi = float(med_val), float(lo_val), float(hi_val)
        if non_null.dtype.is_integer():
            return f"med {med:g}  [{lo:g}..{hi:g}]"
        return f"med {med:.2f}  [{lo:.2f}..{hi:.2f}]"

    top_val, top_count = non_null.value_counts(sort=True).row(0)
    if int(top_count) == 1:
        return "all unique"
    label = str(top_val)
    if len(label) > 22:
        label = f"{label[:21]}…"
    return f"top '{label}' ({int(top_count)})"


def summarize_dataset_schema(train_df: pl.DataFrame, test_df: pl.DataFrame) -> pl.DataFrame:
    """Build a side-by-side Train-vs-Test schema and distribution profile table."""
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
        rows.append(
            {
                "Column": col,
                "Type": str(tr_series.dtype),
                "Train Missing": tr_missing,
                "Test Missing": te_missing,
                "Unique (Train)": int(non_null.n_unique()),
                "Train Summary": _summarize_column(non_null),
            }
        )

    return pl.DataFrame(rows)
