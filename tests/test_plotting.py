"""Headless tests for the shared kaggle_style package and Titanic figure builders."""

from __future__ import annotations

import io
from collections.abc import Iterator
from typing import Any, cast

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from titanic_helpers import (
    plot_ablation_progression,
    plot_age_survival_distribution,
    plot_baseline_cv_comparison,
    plot_block_importance,
    plot_effect_size_comparison,
    plot_fare_transformation,
    plot_missingness_comparison,
    plot_numerical_correlations,
    plot_oof_diagnostics,
    plot_sex_pclass_age_interaction,
    plot_subgroup_uncertainty_and_gains,
    plot_survival_overview_grid,
)

from kaggle_style import (
    DARK_THEME_COLORS,
    SERIES_PALETTE,
    THEME_COLORS,
    add_figure_header,
    apply_theme,
    contrast_text_color,
    diverging_cmap,
    family_badge_styles,
    get_active_theme,
    plot_theme,
    render_table,
    sequential_cmap,
    theme_colors,
    validate_figsize,
)


@pytest.fixture(autouse=True)
def _headless_matplotlib() -> Iterator[None]:
    matplotlib.use("Agg")
    leaked: list[int] = []
    with plt.rc_context():
        apply_theme("light")
        try:
            yield
        finally:
            apply_theme("light")
            leaked = list(plt.get_fignums())
            plt.close("all")
    assert leaked == []


def _render_png(fig: Figure) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    return buf.getvalue()


def _sample_titanic_frames() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    rng = np.random.default_rng(7)
    n_tr, n_te = 80, 40
    pclass_tr = rng.choice([1, 2, 3], size=n_tr).tolist()
    sex_tr = rng.choice(["male", "female"], size=n_tr).tolist()
    age_tr: list[float | None] = [
        None if i % 5 == 0 else float(rng.uniform(1, 70)) for i in range(n_tr)
    ]
    fare_tr = [512.33 if i == 0 else float(rng.uniform(7, 90)) for i in range(n_tr)]
    cabin_tr: list[str | None] = [None if i % 3 else f"C{i}" for i in range(n_tr)]
    emb_tr: list[str | None] = [
        None if i == 0 else rng.choice(["S", "C", "Q"]) for i in range(n_tr)
    ]
    sib_tr = rng.integers(0, 4, size=n_tr).tolist()
    par_tr = rng.integers(0, 3, size=n_tr).tolist()
    surv_tr = [
        int((s == "female") or (a is not None and a <= 12) or (i % 7 == 0))
        for i, (s, a) in enumerate(zip(sex_tr, age_tr, strict=True))
    ]
    tix_tr = ["PC 17755" if i < 4 else f"T{1000 + i}" for i in range(n_tr)]
    titles = ["Mr", "Mrs", "Miss", "Master", "Rare"]

    train_df = pl.DataFrame(
        {
            "PassengerId": list(range(1, n_tr + 1)),
            "Survived": surv_tr,
            "Pclass": pclass_tr,
            "Sex": sex_tr,
            "Age": age_tr,
            "SibSp": sib_tr,
            "Parch": par_tr,
            "Ticket": tix_tr,
            "Fare": fare_tr,
            "Cabin": cabin_tr,
            "Embarked": emb_tr,
        }
    )
    test_df = pl.DataFrame(
        {
            "PassengerId": list(range(1001, 1001 + n_te)),
            "Pclass": rng.choice([1, 2, 3], size=n_te).tolist(),
            "Sex": rng.choice(["male", "female"], size=n_te).tolist(),
            "Age": [None if i % 4 == 0 else float(rng.uniform(2, 68)) for i in range(n_te)],
            "SibSp": rng.integers(0, 3, size=n_te).tolist(),
            "Parch": rng.integers(0, 2, size=n_te).tolist(),
            "Ticket": [f"T{2000 + i}" for i in range(n_te)],
            "Fare": [None if i == 0 else float(rng.uniform(7, 80)) for i in range(n_te)],
            "Cabin": [None if i % 3 else f"B{i}" for i in range(n_te)],
            "Embarked": rng.choice(["S", "C", "Q"], size=n_te).tolist(),
        }
    )
    train_eda = train_df.with_columns(
        pl.lit(2).alias("TicketGroupSize"),
        (pl.col("Fare") / 2.0).alias("FarePerPerson"),
        (pl.col("SibSp") + pl.col("Parch") + 1).alias("Family_Size"),
        pl.col("Cabin").is_not_null().cast(pl.Int64).alias("HasCabin"),
        pl.Series("Title", [titles[i % len(titles)] for i in range(n_tr)]),
    )
    return train_df, test_df, train_eda


def test_theme_switching_and_context_manager() -> None:
    assert len(SERIES_PALETTE) >= 6
    assert THEME_COLORS["canvas"] == "#FFFFFF"
    assert DARK_THEME_COLORS["canvas"] == "#0D1117"

    apply_theme("light")
    assert get_active_theme() == "light"
    assert plt.rcParams["figure.facecolor"] == THEME_COLORS["canvas"]

    with plot_theme("dark"):
        assert get_active_theme() == "dark"
        assert theme_colors()["canvas"] == DARK_THEME_COLORS["canvas"]
        assert plt.rcParams["figure.facecolor"] == DARK_THEME_COLORS["canvas"]

    assert get_active_theme() == "light"
    assert plt.rcParams["figure.facecolor"] == THEME_COLORS["canvas"]

    with pytest.raises(ValueError, match="theme must be"):
        apply_theme(cast(Any, "sepia"))


def test_validate_figsize_and_colormaps() -> None:
    assert validate_figsize((10, 4.5)) == (10.0, 4.5)
    for bad in [(0, 4), (-2, 4), (float("nan"), 4), (True, 4), (10,)]:
        with pytest.raises(ValueError, match="figsize"):
            validate_figsize(cast(Any, bad))

    assert contrast_text_color("#FFFFFF") == "#151513"
    assert contrast_text_color("#151513") == "#FFFFFF"
    assert contrast_text_color("#0D1117", DARK_THEME_COLORS) == "#F2F0EB"
    assert diverging_cmap("light").name != diverging_cmap("dark").name
    assert sequential_cmap("light").name != sequential_cmap("dark").name


def test_render_table_light_dark_and_escaping() -> None:
    df = pl.DataFrame(
        {
            "Model": ["TabICL v2 <alpha>", "XGBoost"],
            "Family": ["Foundation", "Tree"],
            "Acc": [0.841, 0.837],
            "Note": [None, "ok"],
        }
    )
    tbl = render_table(
        df,
        kicker="Model Arena",
        title="Benchmark <Results>",
        subtitle="Comparing paradigms",
        footer="Lower Brier is better",
        key_column="Model",
        highlight_rows=[0],
        badge_columns={"Family": family_badge_styles("light")},
        formats={"Acc": "{:.1%}"},
    )
    html_light = tbl.to_html()
    assert "MODEL ARENA" in html_light.upper()
    assert "Benchmark &lt;Results&gt;" in html_light
    assert "TabICL v2 &lt;alpha&gt;" in html_light
    assert "84.1%" in html_light
    assert "tabular-nums" in html_light
    assert THEME_COLORS["highlight"] in html_light

    with plot_theme("dark"):
        html_dark = tbl.to_html()
    assert DARK_THEME_COLORS["canvas"] in html_dark
    assert DARK_THEME_COLORS["highlight"] in html_dark

    empty_html = render_table(pl.DataFrame({"A": pl.Series([], dtype=pl.Int64)})).to_html()
    assert "No records to display." in empty_html


def test_add_figure_header_adds_kicker_bar_and_footer() -> None:
    fig, ax = plt.subplots(figsize=(9.0, 4.0), constrained_layout=True)
    ax.plot([0, 1], [0, 1])
    add_figure_header(
        fig,
        "Sample Title",
        "Sample Subtitle",
        kicker="Diagnostics",
        footer="Sample Footer",
    )
    try:
        texts = [t.get_text() for t in fig.texts]
        assert "DIAGNOSTICS" in texts
        assert "Sample Title" in texts
        assert "Sample Subtitle" in texts
        assert "Sample Footer" in texts
        assert any(isinstance(p, Rectangle) for p in fig.patches)
        assert len(_render_png(fig)) > 1000
    finally:
        plt.close(fig)


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_all_titanic_figures_render_in_light_and_dark(theme: str) -> None:
    train_df, test_df, train_eda = _sample_titanic_frames()
    assoc_df = pl.DataFrame(
        [
            {"Pair": "Pclass -> Fare", "Metric": "ANOVA omega^2", "Train": 0.35, "Test": 0.38},
            {"Pair": "Pclass -> Age", "Metric": "ANOVA omega^2", "Train": 0.14, "Test": 0.25},
            {
                "Pair": "Pclass <-> Embarked",
                "Metric": "Bergsma Cramer's V",
                "Train": 0.26,
                "Test": 0.31,
            },
            {"Pair": "Sex <-> Parch", "Metric": "Bergsma Cramer's V", "Train": 0.24, "Test": 0.21},
        ]
    )
    baseline_df = pl.DataFrame(
        [
            {
                "Model": "TabICL v2",
                "RSKF Acc": 0.834,
                "RSKF SD": 0.026,
                "SGKF Acc": 0.841,
                "RSKF Brier": 0.1207,
            },
            {
                "Model": "XGBoost",
                "RSKF Acc": 0.837,
                "RSKF SD": 0.019,
                "SGKF Acc": 0.827,
                "RSKF Brier": 0.1211,
            },
            {
                "Model": "Logistic Regression",
                "RSKF Acc": 0.833,
                "RSKF SD": 0.024,
                "SGKF Acc": 0.830,
                "RSKF Brier": 0.1241,
            },
        ]
    )
    families = {"TabICL v2": "Foundation", "XGBoost": "Tree", "Logistic Regression": "Linear"}
    ablation_df = pl.DataFrame(
        {
            "Feature Set": ["1", "2", "3", "4", "5"],
            "Logistic Regression": [0.80, 0.82, 0.825, 0.833, 0.823],
            "XGBoost": [0.83, 0.835, 0.840, 0.837, 0.834],
            "Mean Acc": [0.815, 0.8275, 0.8325, 0.835, 0.8285],
        }
    )
    imp_df = pl.DataFrame(
        {
            "Feature Block": ["Sex + Name (Title)", "Class + Fare + Cabin", "Port of Embarkation"],
            "Block Perm ΔBrier": [0.156, 0.050, 0.001],
            "Perm SD": [0.020, 0.010, 0.001],
            "LOCO ΔBrier": [0.062, 0.019, -0.0012],
        }
    )
    y = train_df["Survived"].to_numpy()
    rng = np.random.default_rng(1)
    p1 = np.clip(0.2 + 0.6 * y + rng.normal(0, 0.2, len(y)), 0.02, 0.98)
    p2 = np.clip(0.15 + 0.7 * y + rng.normal(0, 0.18, len(y)), 0.02, 0.98)
    delta_df = pl.DataFrame(
        {
            "Sex": ["male", "female", "male", "female"],
            "Pclass": [1, 3, 2, 3],
            "AgeBucket": ["Adult / Missing", "Adult / Missing", "Adult / Missing", "Child (<=12)"],
            "Inductive Errors": [50, 47, 8, 4],
            "Group-Aware Errors": [41, 42, 8, 3],
        }
    )
    conformal_df = pl.DataFrame(
        {
            "Stratum": ["male_P1", "female_P3", "female_P1"],
            "Count": [122, 144, 94],
            "Singleton Rate": [0.45, 0.64, 1.00],
            "Uncertain {0,1}": [0.55, 0.36, 0.00],
            "Coverage": [0.893, 0.905, 0.957],
        }
    )

    builders = [
        lambda: plot_missingness_comparison(train_df, test_df),
        lambda: plot_effect_size_comparison(assoc_df, len(train_df), len(test_df)),
        lambda: plot_numerical_correlations(train_df, test_df),
        lambda: plot_age_survival_distribution(train_df),
        lambda: plot_fare_transformation(train_eda),
        lambda: plot_survival_overview_grid(train_eda),
        lambda: plot_sex_pclass_age_interaction(train_df),
        lambda: plot_baseline_cv_comparison(baseline_df, families),
        lambda: plot_baseline_cv_comparison(baseline_df.drop("RSKF Brier"), families),
        lambda: plot_ablation_progression(ablation_df, ["Logistic Regression", "XGBoost"]),
        lambda: plot_block_importance(imp_df),
        lambda: plot_oof_diagnostics(y, p1, (p1 >= 0.5).astype(int)),
        lambda: plot_oof_diagnostics(
            y,
            p2,
            (p2 >= 0.5).astype(int),
            title_subject="Stage-2 GLMM",
            baseline_oof_prob=p1,
        ),
        lambda: plot_subgroup_uncertainty_and_gains(delta_df, conformal_df, alpha=0.10),
    ]

    with plot_theme(cast(Any, theme)):
        for build_fig in builders:
            fig = build_fig()
            try:
                assert isinstance(fig, Figure)
                assert any(isinstance(p, Rectangle) for p in fig.patches)
                assert len(_render_png(fig)) > 5000
            finally:
                plt.close(fig)
