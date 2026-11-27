"""SHAP computation and cross-fold feature-rank stability."""

from .shap_analysis import compute_shap_importance, rank_stability

__all__ = ["compute_shap_importance", "rank_stability"]
