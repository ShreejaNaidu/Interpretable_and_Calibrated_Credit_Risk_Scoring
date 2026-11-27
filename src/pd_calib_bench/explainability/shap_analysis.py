from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def compute_shap_importance(
    fitted_model,
    background: pd.DataFrame,
    evaluation: pd.DataFrame,
    *,
    seed: int = 42,
    background_size: int = 64,
    evaluation_size: int = 64,
) -> pd.DataFrame:
    """Compute model-agnostic SHAP importance for the default probability."""
    try:
        import shap
    except ImportError as error:
        raise ImportError(
            "SHAP analysis requires the optional 'shap' dependency. "
            "Install with `pip install -e \".[all]\"`."
        ) from error
    if background.empty or evaluation.empty:
        raise ValueError("SHAP background and evaluation data must be non-empty.")

    background_sample = background.sample(
        n=min(background_size, len(background)), random_state=seed
    )
    evaluation_sample = evaluation.sample(
        n=min(evaluation_size, len(evaluation)), random_state=seed
    )
    masker = shap.maskers.Independent(
        fitted_model.transform(background_sample),
        max_samples=len(background_sample),
    )
    explainer = shap.Explainer(
        lambda values: fitted_model.estimator.predict_proba(values)[:, 1],
        masker,
        algorithm="permutation",
        feature_names=fitted_model.feature_names,
    )
    explanation = explainer(
        fitted_model.transform(evaluation_sample),
        max_evals=2 * len(fitted_model.feature_names) + 1,
        silent=True,
    )
    values = np.asarray(explanation.values)
    if values.ndim == 3:
        values = values[:, :, -1]
    importance = np.mean(np.abs(values), axis=0)
    return pd.DataFrame(
        {"feature": fitted_model.feature_names, "mean_abs_shap": importance}
    ).sort_values("mean_abs_shap", ascending=False, ignore_index=True)


def rank_stability(
    importances: dict[int, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return fold-level feature ranks and pairwise Spearman correlations."""
    if len(importances) < 2:
        raise ValueError("Rank stability requires SHAP importances from at least 2 folds.")
    rankings = []
    rank_series = {}
    for fold, table in sorted(importances.items()):
        if not {"feature", "mean_abs_shap"}.issubset(table.columns):
            raise ValueError("Each importance table must have feature and mean_abs_shap.")
        ranks = table.set_index("feature")["mean_abs_shap"].rank(
            ascending=False, method="average"
        )
        rank_series[fold] = ranks
        rankings.append(
            pd.DataFrame(
                {"fold": fold, "feature": ranks.index, "rank": ranks.to_numpy()}
            )
        )
    correlation_rows = []
    for left, right in combinations(sorted(rank_series), 2):
        common = rank_series[left].index.intersection(rank_series[right].index)
        if len(common) < 2:
            raise ValueError("Each fold must share at least two features.")
        statistic = spearmanr(
            rank_series[left].loc[common], rank_series[right].loc[common]
        ).statistic
        correlation_rows.append(
            {"fold_a": left, "fold_b": right, "spearman_rank_correlation": statistic}
        )
    return pd.concat(rankings, ignore_index=True), pd.DataFrame(correlation_rows)
