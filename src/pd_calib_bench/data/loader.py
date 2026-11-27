from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


TARGET_COLUMN = "default.payment.next.month"
ID_COLUMN = "ID"


@dataclass(frozen=True)
class CreditDataset:
    """Features, target, and original table."""

    features: pd.DataFrame
    target: pd.Series
    raw: pd.DataFrame


def load_credit_dataset(path: str | Path) -> CreditDataset:
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Credit dataset not found: {csv_path}")

    raw = pd.read_csv(csv_path)
    missing = {TARGET_COLUMN, ID_COLUMN}.difference(raw.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    if raw.empty:
        raise ValueError(f"Credit dataset is empty: {csv_path}")

    target = raw[TARGET_COLUMN]
    classes = set(target.dropna().unique())
    if target.isna().any() or classes != {0, 1}:
        raise ValueError(
            f"{TARGET_COLUMN} must contain both binary classes 0 and 1 without nulls."
        )
    features = raw.drop(columns=[ID_COLUMN, TARGET_COLUMN])
    non_numeric = features.select_dtypes(exclude="number").columns.tolist()
    if non_numeric:
        raise ValueError(f"Expected numeric predictors; found {non_numeric}")

    return CreditDataset(
        features=features,
        target=target.astype("int64"),
        raw=raw,
    )
