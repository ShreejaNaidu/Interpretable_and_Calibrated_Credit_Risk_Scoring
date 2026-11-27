"""Discrimination, calibration, and reliability-diagram evaluation."""

from .metrics import evaluate_probabilities, expected_calibration_error

__all__ = ["evaluate_probabilities", "expected_calibration_error"]
