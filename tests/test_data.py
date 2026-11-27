import numpy as np
import pandas as pd

from pd_calib_bench.data.loader import load_credit_dataset
from pd_calib_bench.data.splits import make_experiment_splits


def _sample():
    n = 100
    labels = pd.Series(np.tile([0, 1], n // 2))
    features = pd.DataFrame(
        {
            "LIMIT_BAL": np.arange(n) * 1000.0,
            "AGE": np.arange(n) % 40 + 20,
        }
    )
    return features, labels


def test_loader_drops_id_and_target(tmp_path):
    table = pd.DataFrame(
        {
            "ID": [1, 2, 3, 4],
            "FEATURE": [1.0, 2.0, 3.0, 4.0],
            "default.payment.next.month": [0, 1, 0, 1],
        }
    )
    path = tmp_path / "credit.csv"
    table.to_csv(path, index=False)
    dataset = load_credit_dataset(path)
    assert dataset.features.columns.tolist() == ["FEATURE"]
    assert "ID" not in dataset.features
    assert dataset.target.tolist() == [0, 1, 0, 1]


def test_outer_cv_split_indices_do_not_overlap():
    features, target = _sample()
    splits = make_experiment_splits(
        features, target, "in_distribution", folds=2
    )
    assert len(splits) == 2
    for split in splits:
        groups = [
            split.train,
            split.source_calibration,
            split.adapt_fit,
            split.adapt_calibration,
            split.test,
        ]
        assert all(len(group) > 0 for group in groups)
        assert sum(len(group) for group in groups) == len(set(np.concatenate(groups)))


def test_shift_splits_hold_out_expected_population():
    features, target = _sample()
    population_splits = make_experiment_splits(
        features,
        target,
        "population_shift",
        target_adaptation_sizes=(0.5, 1.0),
    )
    baseline, half_budget, full_budget = population_splits
    assert features.iloc[baseline.test]["LIMIT_BAL"].min() >= features[
        "LIMIT_BAL"
    ].quantile(0.8)
    assert baseline.target_adaptation_fraction == 0
    assert baseline.target_adaptation_n == 0
    assert half_budget.target_adaptation_fraction == 0.5
    assert full_budget.target_adaptation_fraction == 1
    assert len(set(half_budget.adapt_fit) | set(half_budget.adapt_calibration)) == (
        half_budget.target_adaptation_n
    )
    assert len(set(full_budget.adapt_fit) | set(full_budget.adapt_calibration)) == (
        full_budget.target_adaptation_n
    )

    full_adaptation = set(full_budget.adapt_fit) | set(full_budget.adapt_calibration)
    half_adaptation = set(half_budget.adapt_fit) | set(half_budget.adapt_calibration)
    assert half_adaptation.issubset(full_adaptation)
    target_population = set(
        np.flatnonzero(
            features["LIMIT_BAL"].to_numpy()
            >= features["LIMIT_BAL"].quantile(0.8)
        )
    )
    assert full_adaptation == target_population - set(baseline.test)
    for split in population_splits:
        assert np.array_equal(split.test, baseline.test)
        assert np.array_equal(split.train, baseline.train)
        assert np.array_equal(split.source_calibration, baseline.source_calibration)
        groups = [
            split.train,
            split.source_calibration,
            split.adapt_fit,
            split.adapt_calibration,
            split.test,
        ]
        all_indices = np.concatenate(groups)
        assert len(all_indices) == len(np.unique(all_indices))
        target_adaptation = np.concatenate(
            (split.adapt_fit, split.adapt_calibration)
        )
        assert set(target_adaptation).issubset(target_population)
        assert set(target_adaptation).isdisjoint(split.test)

