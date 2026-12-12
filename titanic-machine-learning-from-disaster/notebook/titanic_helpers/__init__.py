"""Plotting, statistical, calibration, and conformal helpers for the Titanic notebook."""

from __future__ import annotations

from kaggle_style import (
    apply_theme,
    family_badge_styles,
    plot_theme,
    render_table,
)
from titanic_helpers.plotting import (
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
from titanic_helpers.stats import (
    CorpDecomposition,
    bayesian_correlated_ttest,
    corp_brier_decomposition,
    cramers_v,
    greedy_ensemble_weights,
    mondrian_conformal_oof,
    omega_squared,
    pairwise_corr,
    summarize_dataset_schema,
)

__all__ = [
    "CorpDecomposition",
    "apply_theme",
    "bayesian_correlated_ttest",
    "corp_brier_decomposition",
    "cramers_v",
    "family_badge_styles",
    "greedy_ensemble_weights",
    "mondrian_conformal_oof",
    "omega_squared",
    "pairwise_corr",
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
    "render_table",
    "summarize_dataset_schema",
]
