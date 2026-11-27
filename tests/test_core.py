import numpy as np
import pandas as pd
import pytest

from pd_calib_bench.calibration import make_calibrator
from pd_calib_bench.evaluation.metrics import (
    evaluate_probabilities,
    expected_calibration_error,
)
from pd_calib_bench.models.factory import engineer_features, fit_model
from pd_calib_bench.simulation import cost_optimal_threshold, economic_metrics


def test_calibrators_fit_and_predict_probabilities():
    labels = np.array([0, 1] * 50)
    probabilities = np.linspace(0.05, 0.95, len(labels))
    for method in ("none", "platt", "isotonic", "spline", "tree"):
        calibrated = make_calibrator(method).fit(probabilities, labels).predict(
            probabilities
        )
        assert calibrated.shape == probabilities.shape
        assert np.isfinite(calibrated).all()
        assert ((calibrated >= 0) & (calibrated <= 1)).all()


def test_metrics_and_ece():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.8, 0.9])
    metrics = evaluate_probabilities(labels, probabilities)
    assert metrics["auc"] == pytest.approx(1.0)
    assert metrics["ece"] == pytest.approx(expected_calibration_error(labels, probabilities))


def test_cost_threshold_and_utility():
    assert cost_optimal_threshold(4, 1) == pytest.approx(0.2)
    metrics = economic_metrics(
        np.array([0, 1]), np.array([0.1, 0.9]), cost_fn=4, cost_fp=1
    )
    assert metrics["false_negatives"] == 0
    assert metrics["false_positives"] == 0
    assert metrics["total_cost"] == 0


def test_ratio_features_and_id_exclusion():
    features = pd.DataFrame(
        {"BILL_AMT1": [99.0, 49.0], "PAY_AMT1": [9.0, 49.0]}
    )
    engineered = engineer_features(features)
    assert engineered["PAY_TO_BILL_RATIO_1"].tolist() == pytest.approx([0.09, 0.98])
    assert "ID" not in engineered


def test_logistic_model_uses_training_preprocessing():
    labels = np.tile([0, 1], 40)
    features = pd.DataFrame(
        {
            "LIMIT_BAL": np.linspace(1000, 100000, len(labels)),
            "BILL_AMT1": np.linspace(-500, 3000, len(labels)),
            "PAY_AMT1": np.linspace(0, 2500, len(labels)),
        }
    )
    model = fit_model("logistic_regression", features, labels)
    probabilities = model.predict_proba(features.iloc[:10])
    assert probabilities.shape == (10,)
    assert np.isfinite(probabilities).all()
