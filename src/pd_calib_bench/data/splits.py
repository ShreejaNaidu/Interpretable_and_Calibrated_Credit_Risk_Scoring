from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split


@dataclass(frozen=True)
class ExperimentSplit:
    """Non-overlapping train, adaptation, and held-out evaluation indices."""

    scenario: str
    fold: int
    train: np.ndarray
    source_calibration: np.ndarray
    adapt_fit: np.ndarray
    adapt_calibration: np.ndarray
    test: np.ndarray
    target_adaptation_fraction: float | None = None
    target_adaptation_n: int = 0


def _partition_adaptation(
    indices: np.ndarray, labels: pd.Series, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    fit, calibration = train_test_split(
        indices,
        test_size=0.5,
        random_state=seed,
        stratify=labels.iloc[indices],
    )
    return np.asarray(fit), np.asarray(calibration)


def _nested_target_subsets(
    indices: np.ndarray,
    labels: pd.Series,
    fractions: tuple[float, ...],
    seed: int,
) -> dict[float, np.ndarray]:
    rng = np.random.default_rng(seed)
    class_indices = {
        label: rng.permutation(indices[labels.iloc[indices].to_numpy() == label])
        for label in np.unique(labels.iloc[indices])
    }
    subsets = {}
    for fraction in fractions:
        selected = []
        for label, rows in class_indices.items():
            count = len(rows) if fraction == 1 else round(len(rows) * fraction)
            if count < 2:
                raise ValueError(
                    f"Target adaptation fraction {fraction:g} provides fewer than "
                    f"two examples of class {label}; use a larger fraction."
                )
            selected.extend(rows[:count])
        subsets[fraction] = np.asarray(selected, dtype=int)
    return subsets


def _partition_training_data(
    indices: np.ndarray, labels: pd.Series, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train, reserved = train_test_split(
        indices,
        test_size=0.4,
        random_state=seed,
        stratify=labels.iloc[indices],
    )
    source_calibration, adaptation_pool = train_test_split(
        reserved,
        test_size=0.5,
        random_state=seed + 1,
        stratify=labels.iloc[reserved],
    )
    adapt_fit, adapt_calibration = _partition_adaptation(
        np.asarray(adaptation_pool), labels, seed + 2
    )
    return (
        np.asarray(train),
        np.asarray(source_calibration),
        adapt_fit,
        adapt_calibration,
    )


def make_experiment_splits(
    features: pd.DataFrame,
    target: pd.Series,
    scenario: str,
    *,
    folds: int = 5,
    seed: int = 42,
    target_adaptation_sizes: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0),
) -> list[ExperimentSplit]:
    """Create outer CV or covariate-shift splits.

    Population shift holds out the top 20% of LIMIT_BAL as the target
    population, splits it into disjoint adaptation and test cohorts, and
    creates nested labeled adaptation budgets. Each budget is split into
    disjoint model-fit and calibration cohorts.
    """
    all_indices = np.arange(len(target))
    if scenario == "in_distribution":
        if folds < 2:
            raise ValueError("In-distribution evaluation requires at least 2 folds.")
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        output = []
        for fold, (outer_train, test) in enumerate(
            splitter.split(features, target), start=1
        ):
            train, source_calibration, adapt_fit, adapt_calibration = _partition_training_data(
                outer_train,
                target,
                seed + fold,
            )
            output.append(
                ExperimentSplit(
                    scenario,
                    fold,
                    train,
                    source_calibration,
                    adapt_fit,
                    adapt_calibration,
                    np.asarray(test),
                )
            )
        return output

    if scenario == "population_shift":
        if "LIMIT_BAL" not in features:
            raise ValueError("Population-shift split requires the LIMIT_BAL feature.")
        if (
            not target_adaptation_sizes
            or any(
                not np.isfinite(size) or size <= 0 or size > 1
                for size in target_adaptation_sizes
            )
            or len(set(target_adaptation_sizes)) != len(target_adaptation_sizes)
        ):
            raise ValueError(
                "Target adaptation sizes must be unique fractions in (0, 1]."
            )
        target_adaptation_sizes = tuple(sorted(target_adaptation_sizes))
        cutoff = features["LIMIT_BAL"].quantile(0.8)
        source = all_indices[features["LIMIT_BAL"].to_numpy() < cutoff]
        target_indices = all_indices[features["LIMIT_BAL"].to_numpy() >= cutoff]
        if len(source) < 10 or len(target_indices) < 4:
            raise ValueError("Insufficient rows for the LIMIT_BAL population split.")
        target_adaptation_pool, test = train_test_split(
            target_indices,
            test_size=0.5,
            random_state=seed + 1,
            stratify=target.iloc[target_indices],
        )
        train, source_calibration = train_test_split(
            source,
            test_size=0.2,
            random_state=seed,
            stratify=target.iloc[source],
        )
        output = [
            ExperimentSplit(
                scenario,
                1,
                np.asarray(train),
                np.asarray(source_calibration),
                np.array([], dtype=int),
                np.array([], dtype=int),
                np.asarray(test),
                0.0,
                0,
            )
        ]
        budget_subsets = _nested_target_subsets(
            np.asarray(target_adaptation_pool),
            target,
            target_adaptation_sizes,
            seed + 2,
        )
        for fraction, budget_indices in budget_subsets.items():
            adapt_fit, adapt_calibration = _partition_adaptation(
                budget_indices,
                target,
                seed + 100 + int(fraction * 10_000),
            )
            output.append(
                ExperimentSplit(
                    scenario,
                    1,
                    np.asarray(train),
                    np.asarray(source_calibration),
                    adapt_fit,
                    adapt_calibration,
                    np.asarray(test),
                    fraction,
                    len(budget_indices),
                )
            )
        return output

    raise ValueError(f"Unknown shift scenario: {scenario}")
