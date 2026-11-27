from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


def reliability_table(
    labels: np.ndarray, probabilities: np.ndarray, *, bins: int = 10
) -> pd.DataFrame:
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if bins < 1:
        raise ValueError("Reliability diagrams require at least one bin.")
    if len(y) != len(p) or len(y) == 0:
        raise ValueError("Labels and probabilities must be non-empty and aligned.")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all():
        raise ValueError("Labels must be binary and probabilities finite.")
    if ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilities must be between 0 and 1.")
    edges = np.linspace(0.0, 1.0, bins + 1)
    bin_id = np.minimum(np.digitize(p, edges[1:-1], right=False), bins - 1)
    records = []
    for index in range(bins):
        mask = bin_id == index
        if mask.any():
            records.append(
                {
                    "bin": index,
                    "count": int(mask.sum()),
                    "mean_probability": float(p[mask].mean()),
                    "observed_rate": float(y[mask].mean()),
                }
            )
    return pd.DataFrame(records)


def expected_calibration_error(
    labels: np.ndarray, probabilities: np.ndarray, *, bins: int = 10
) -> float:
    table = reliability_table(labels, probabilities, bins=bins)
    return float(
        np.sum(
            table["count"].to_numpy()
            / table["count"].sum()
            * np.abs(
                table["observed_rate"].to_numpy()
                - table["mean_probability"].to_numpy()
            )
        )
    )


def evaluate_probabilities(
    labels: np.ndarray, probabilities: np.ndarray, *, ece_bins: int = 10
) -> dict[str, float]:
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if len(y) != len(p) or len(y) == 0 or len(np.unique(y)) != 2:
        raise ValueError("Evaluation needs aligned, non-empty labels with both classes.")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all():
        raise ValueError("Evaluation labels must be binary and probabilities finite.")
    if ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilities must be between 0 and 1.")
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return {
        "auc": float(roc_auc_score(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p, bins=ece_bins),
    }


def plot_reliability_diagrams(
    labels: np.ndarray,
    predictions: dict[str, np.ndarray],
    output_path: str,
    *,
    bins: int = 10,
) -> None:
    import matplotlib.pyplot as plt

    if not predictions:
        raise ValueError("At least one prediction series is required.")
    fig, axis = plt.subplots(figsize=(7, 7))
    axis.plot([0, 1], [0, 1], linestyle="--", color="black", label="Perfect calibration")
    for name, values in predictions.items():
        table = reliability_table(labels, values, bins=bins)
        axis.plot(
            table["mean_probability"],
            table["observed_rate"],
            marker="o",
            label=name,
        )
    axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability", ylabel="Observed default rate")
    axis.legend()
    axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
