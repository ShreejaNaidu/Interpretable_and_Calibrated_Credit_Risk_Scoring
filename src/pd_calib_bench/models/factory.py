from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


MODELS = ("logistic_regression", "ebm", "xgboost", "lightgbm", "tabnet")
IMBALANCE_VARIANTS = ("raw", "undersample_prior_corrected", "smote")


def engineer_features(features: pd.DataFrame) -> pd.DataFrame:
    """Create repayment-to-bill ratios without using row ID or target."""
    output = features.copy()
    for month in range(1, 7):
        bill = f"BILL_AMT{month}"
        payment = f"PAY_AMT{month}"
        if bill in output.columns and payment in output.columns:
            output[f"PAY_TO_BILL_RATIO_{month}"] = (
                output[payment] / (output[bill].abs() + 1.0)
            )
    return output.replace([np.inf, -np.inf], np.nan)


def _make_estimator(name: str, seed: int):
    if name == "logistic_regression":
        return LogisticRegression(
            max_iter=2000,
            solver="lbfgs",
            random_state=seed,
        )
    if name == "ebm":
        try:
            from interpret.glassbox import ExplainableBoostingClassifier
        except ImportError as error:
            raise ImportError(
                "EBM requires the optional 'interpret-core' dependency. "
                "Install with `pip install -e \".[all]\"`."
            ) from error
        return ExplainableBoostingClassifier(
            max_rounds=300, outer_bags=4, random_state=seed, n_jobs=-1
        )
    if name == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as error:
            raise ImportError(
                "XGBoost requires the optional 'xgboost' dependency. "
                "Install with `pip install -e \".[all]\"`."
            ) from error
        return XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=seed,
        )
    if name == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
        except ImportError as error:
            raise ImportError(
                "LightGBM requires the optional 'lightgbm' dependency. "
                "Install with `pip install -e \".[all]\"`."
            ) from error
        return LGBMClassifier(
            n_estimators=300,
            learning_rate=0.04,
            num_leaves=31,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=-1,
            verbosity=-1,
        )
    if name == "tabnet":
        try:
            from pytorch_tabnet.tab_model import TabNetClassifier
        except ImportError as error:
            raise ImportError(
                "TabNet requires 'pytorch-tabnet' and 'torch'. "
                "Install with `pip install -e \".[all]\"`."
            ) from error
        return TabNetClassifier(
            n_d=16,
            n_a=16,
            n_steps=4,
            gamma=1.3,
            seed=seed,
            verbose=0,
        )
    raise ValueError(f"Unknown model {name!r}; expected {MODELS}.")


@dataclass
class FittedModel:
    name: str
    estimator: object
    imputer: SimpleImputer
    scaler: StandardScaler
    feature_names: list[str]
    original_prior: float
    sampled_prior: float
    imbalance: str

    def transform(self, features: pd.DataFrame) -> np.ndarray:
        engineered = engineer_features(features).reindex(columns=self.feature_names)
        return self.scaler.transform(self.imputer.transform(engineered))

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        matrix = self.transform(features)
        probabilities = np.asarray(self.estimator.predict_proba(matrix))[:, 1]
        if self.imbalance in ("undersample_prior_corrected", "smote"):
            odds = np.clip(probabilities, 1e-8, 1 - 1e-8) / np.clip(
                1 - probabilities, 1e-8, 1
            )
            correction = (
                self.original_prior
                / (1 - self.original_prior)
                * (1 - self.sampled_prior)
                / self.sampled_prior
            )
            probabilities = odds * correction / (1 + odds * correction)
        return np.clip(probabilities, 1e-6, 1 - 1e-6)


def fit_model(
    name: str,
    features: pd.DataFrame,
    labels: np.ndarray,
    *,
    imbalance: str = "raw",
    seed: int = 42,
) -> FittedModel:
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}; expected {MODELS}.")
    if imbalance not in IMBALANCE_VARIANTS:
        raise ValueError(
            f"Unknown imbalance variant {imbalance!r}; expected {IMBALANCE_VARIANTS}."
        )
    y = np.asarray(labels, dtype=np.int64)
    if len(features) != len(y) or len(np.unique(y)) != 2:
        raise ValueError("Model training needs aligned features and both target classes.")

    validation_matrix = None
    validation_labels = None
    if name == "tabnet":
        fit_indices, validation_indices = train_test_split(
            np.arange(len(y)),
            test_size=0.15,
            random_state=seed,
            stratify=y,
        )
        training_features = features.iloc[fit_indices]
        training_labels = y[fit_indices]
        validation_features = features.iloc[validation_indices]
        validation_labels = y[validation_indices]
    else:
        training_features = features
        training_labels = y

    engineered = engineer_features(training_features)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    matrix = scaler.fit_transform(imputer.fit_transform(engineered))
    if name == "tabnet":
        validation_engineered = engineer_features(validation_features).reindex(
            columns=engineered.columns
        )
        validation_matrix = scaler.transform(imputer.transform(validation_engineered))
    original_prior = float(y.mean())
    fit_x, fit_y = matrix, training_labels

    if imbalance == "undersample_prior_corrected":
        rng = np.random.default_rng(seed)
        class_indices = [np.flatnonzero(fit_y == label) for label in (0, 1)]
        if min(map(len, class_indices)) == 0:
            raise ValueError("Undersampling requires both target classes.")
        sample_count = min(map(len, class_indices))
        chosen = np.concatenate(
            [
                rng.choice(indices, size=sample_count, replace=False)
                for indices in class_indices
            ]
        )
        rng.shuffle(chosen)
        fit_x, fit_y = matrix[chosen], fit_y[chosen]
    elif imbalance == "smote":
        try:
            from imblearn.over_sampling import SMOTE
        except ImportError as error:
            raise ImportError(
                "SMOTE requires imbalanced-learn. "
                "Install with `pip install -e \".[all]\"`."
            ) from error
        minority_count = int(np.bincount(fit_y, minlength=2).min())
        if minority_count < 2:
            raise ValueError("SMOTE needs at least two examples of each class.")
        sampler = SMOTE(
            random_state=seed, k_neighbors=min(5, minority_count - 1)
        )
        fit_x, fit_y = sampler.fit_resample(matrix, fit_y)

    estimator = _make_estimator(name, seed)
    if name == "tabnet":
        estimator.fit(
            fit_x.astype(np.float32),
            fit_y,
            eval_set=[
                (validation_matrix.astype(np.float32), validation_labels)
            ],
            eval_name=["valid"],
            eval_metric=["auc"],
            max_epochs=60,
            patience=8,
            batch_size=min(1024, max(64, len(fit_y))),
            virtual_batch_size=128,
            num_workers=0,
            drop_last=False,
        )
    else:
        estimator.fit(fit_x, fit_y)

    return FittedModel(
        name=name,
        estimator=estimator,
        imputer=imputer,
        scaler=scaler,
        feature_names=engineered.columns.tolist(),
        original_prior=original_prior,
        sampled_prior=float(fit_y.mean()),
        imbalance=imbalance,
    )
