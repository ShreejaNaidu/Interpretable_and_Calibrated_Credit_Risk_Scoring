from __future__ import annotations

import numpy as np
import pandas as pd


def cost_optimal_threshold(cost_fn: float, cost_fp: float) -> float:
    if cost_fn <= 0 or cost_fp <= 0:
        raise ValueError("False-negative and false-positive costs must be positive.")
    return float(cost_fp / (cost_fn + cost_fp))


def economic_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    cost_fn: float,
    cost_fp: float,
    threshold: float | None = None,
) -> dict[str, float | int]:
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if len(y) != len(p) or len(y) == 0:
        raise ValueError("Labels and probabilities must be non-empty and aligned.")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all():
        raise ValueError("Labels must be binary and probabilities finite.")
    if ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilities must be between 0 and 1.")
    if cost_fn <= 0 or cost_fp <= 0:
        raise ValueError("False-negative and false-positive costs must be positive.")
    decision_threshold = (
        cost_optimal_threshold(cost_fn, cost_fp) if threshold is None else threshold
    )
    if not 0 <= decision_threshold <= 1:
        raise ValueError("Decision threshold must be between 0 and 1.")
    decisions = p >= decision_threshold
    false_negative = int(np.sum((y == 1) & ~decisions))
    false_positive = int(np.sum((y == 0) & decisions))
    loss = float(false_negative * cost_fn + false_positive * cost_fp)
    return {
        "threshold": float(decision_threshold),
        "false_negatives": false_negative,
        "false_positives": false_positive,
        "total_cost": loss,
        "cost_per_observation": loss / len(y),
        "utility": -loss,
    }


def simulate_cost_curve(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    cost_fn_values: tuple[float, ...] = (1, 2, 5, 10, 20),
    cost_fp: float = 1.0,
) -> pd.DataFrame:
    if cost_fp <= 0 or not cost_fn_values or any(value <= 0 for value in cost_fn_values):
        raise ValueError("All false-positive and false-negative costs must be positive.")
    rows = []
    for cost_fn in cost_fn_values:
        rows.append(
            {
                "cost_fn": float(cost_fn),
                "cost_fp": float(cost_fp),
                "cost_ratio_fn_fp": float(cost_fn / cost_fp),
                **economic_metrics(
                    labels, probabilities, cost_fn=cost_fn, cost_fp=cost_fp
                ),
            }
        )
    return pd.DataFrame(rows)
