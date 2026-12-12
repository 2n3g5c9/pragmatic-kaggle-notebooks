"""Editorial Matplotlib figure builders for the Titanic notebook."""

from __future__ import annotations

from kaggle_style import apply_theme, plot_theme
from titanic_helpers.plotting._diagnostics import (
    plot_oof_diagnostics,
    plot_subgroup_uncertainty_and_gains,
)
from titanic_helpers.plotting._eda import (
    EMBARKED_LABELS,
    PCLASS_LABELS,
    SEX_LABELS,
    SURVIVAL_LABELS,
    plot_age_survival_distribution,
    plot_effect_size_comparison,
    plot_fare_transformation,
    plot_missingness_comparison,
    plot_numerical_correlations,
    plot_sex_pclass_age_interaction,
    plot_survival_overview_grid,
)
from titanic_helpers.plotting._modeling import (
    plot_ablation_progression,
    plot_baseline_cv_comparison,
    plot_block_importance,
)

__all__ = [
    "EMBARKED_LABELS",
    "PCLASS_LABELS",
    "SEX_LABELS",
    "SURVIVAL_LABELS",
    "apply_theme",
    "plot_ablation_progression",
    "plot_age_survival_distribution",
    "plot_baseline_cv_comparison",
    "plot_block_importance",
    "plot_effect_size_comparison",
    "plot_fare_transformation",
    "plot_missingness_comparison",
    "plot_numerical_correlations",
    "plot_oof_diagnostics",
    "plot_sex_pclass_age_interaction",
    "plot_subgroup_uncertainty_and_gains",
    "plot_survival_overview_grid",
    "plot_theme",
]
