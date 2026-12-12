"""Plotting and statistical helpers for the Titanic notebook."""

from titanic_helpers.plotting import (
    apply_theme,
    plot_ablation_progression,
    plot_age_survival_distribution,
    plot_baseline_cv_comparison,
    plot_effect_size_comparison,
    plot_fare_transformation,
    plot_missingness_comparison,
    plot_numerical_correlations,
    plot_oof_diagnostics,
    plot_permutation_importance,
    plot_sex_pclass_age_interaction,
    plot_survival_overview_grid,
)
from titanic_helpers.stats import (
    cramers_v,
    eta_squared,
    pairwise_corr,
    summarize_dataset_schema,
)

__all__ = [
    "apply_theme",
    "cramers_v",
    "eta_squared",
    "pairwise_corr",
    "plot_ablation_progression",
    "plot_age_survival_distribution",
    "plot_baseline_cv_comparison",
    "plot_effect_size_comparison",
    "plot_fare_transformation",
    "plot_missingness_comparison",
    "plot_numerical_correlations",
    "plot_oof_diagnostics",
    "plot_permutation_importance",
    "plot_sex_pclass_age_interaction",
    "plot_survival_overview_grid",
    "summarize_dataset_schema",
]
