from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer
from sklearn.tree import DecisionTreeClassifier


CALIBRATORS = ("none", "platt", "isotonic", "spline", "tree")


def _probability_column(probabilities: np.ndarray) -> np.ndarray:
    values = np.asarray(probabilities, dtype=float).reshape(-1)
    if not np.isfinite(values).all():
        raise ValueError("Calibration probabilities must be finite.")
    if ((values < 0) | (values > 1)).any():
        raise ValueError("Calibration inputs must be probabilities between 0 and 1.")
    return np.clip(values, 1e-6, 1 - 1e-6).reshape(-1, 1)


def _logit(probabilities: np.ndarray) -> np.ndarray:
    return np.log(probabilities / (1 - probabilities))


class ProbabilityCalibrator:
    def __init__(self, method: str, *, seed: int = 42) -> None:
        if method not in CALIBRATORS:
            raise ValueError(f"Unknown calibrator {method!r}; expected {CALIBRATORS}.")
        self.method = method
        self.seed = seed
        self._model = None
        self._spline = None

    def fit(self, probabilities: np.ndarray, labels: np.ndarray) -> "ProbabilityCalibrator":
        x = _probability_column(probabilities)
        y = np.asarray(labels, dtype=int)
        if len(x) != len(y) or len(np.unique(y)) != 2:
            raise ValueError("Calibration needs aligned probabilities and both classes.")
        if self.method == "none":
            return self
        if self.method == "platt":
            self._model = LogisticRegression(C=1e6, solver="lbfgs", random_state=self.seed)
            self._model.fit(_logit(x), y)
        elif self.method == "isotonic":
            self._model = IsotonicRegression(
                y_min=0.0, y_max=1.0, out_of_bounds="clip"
            ).fit(x[:, 0], y)
        elif self.method == "spline":
            self._spline = SplineTransformer(
                n_knots=5, degree=3, knots="quantile", include_bias=False
            )
            score = _logit(x)
            basis = self._spline.fit_transform(score)
            self._model = LogisticRegression(
                C=1.0, solver="lbfgs", max_iter=1000, random_state=self.seed
            ).fit(basis, y)
        else:
            self._model = DecisionTreeClassifier(
                max_leaf_nodes=6,
                min_samples_leaf=max(20, int(len(y) * 0.02)),
                random_state=self.seed,
            ).fit(x, y)
        return self

    def predict(self, probabilities: np.ndarray) -> np.ndarray:
        x = _probability_column(probabilities)
        if self.method == "none":
            return x[:, 0]
        if self._model is None:
            raise RuntimeError(f"Calibrator {self.method!r} has not been fitted.")
        if self.method == "isotonic":
            calibrated = self._model.predict(x[:, 0])
        elif self.method == "spline":
            if self._spline is None:
                raise RuntimeError("SplineCalib basis has not been fitted.")
            calibrated = self._model.predict_proba(
                self._spline.transform(_logit(x))
            )[:, 1]
        elif self.method == "platt":
            calibrated = self._model.predict_proba(_logit(x))[:, 1]
        else:
            calibrated = self._model.predict_proba(x)[:, 1]
        return np.clip(np.asarray(calibrated, dtype=float), 1e-6, 1 - 1e-6)


def make_calibrator(method: str, *, seed: int = 42) -> ProbabilityCalibrator:
    return ProbabilityCalibrator(method, seed=seed)
