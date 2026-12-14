"""Feature preprocessing for NSL-KDD.

- The three symbolic features (protocol_type, service, flag) are one-hot encoded.
  ``handle_unknown="ignore"`` matters here: the NSL-KDD *test* set contains
  ``service`` values never seen in training, and we must not crash or leak test
  information — unseen categories simply encode as all-zeros.
- Numeric features are standardised (zero mean, unit variance), fit on the
  training split only, so no test statistics leak into the transform.
- Labels are produced in two forms: binary (normal=0 / attack=1) and multi-class
  (a fixed, deterministic Normal/DoS/Probe/R2L/U2R ordering).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL_COLUMNS, CATEGORY_ORDER, FEATURE_COLUMNS

NUMERIC_COLUMNS: list[str] = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_COLUMNS]

# Deterministic category <-> index maps (independent of data ordering).
CATEGORY_TO_INDEX: dict[str, int] = {c: i for i, c in enumerate(CATEGORY_ORDER)}
INDEX_TO_CATEGORY: dict[int, str] = {i: c for c, i in CATEGORY_TO_INDEX.items()}


@dataclass
class Prepared:
    """Transformed matrices and label vectors for a train/test split."""

    x_train: np.ndarray
    x_test: np.ndarray
    y_train_binary: np.ndarray
    y_test_binary: np.ndarray
    y_train_multi: np.ndarray
    y_test_multi: np.ndarray
    feature_names: list[str]
    transformer: ColumnTransformer


def _build_transformer() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLUMNS,
            ),
            ("num", StandardScaler(), NUMERIC_COLUMNS),
        ],
        remainder="drop",
    )


def _multi_labels(df: pd.DataFrame) -> np.ndarray:
    return df["category"].map(CATEGORY_TO_INDEX).to_numpy(dtype=np.int64)


def prepare(train: pd.DataFrame, test: pd.DataFrame) -> Prepared:
    """Fit preprocessing on *train* and transform both splits."""
    transformer = _build_transformer()
    x_train = transformer.fit_transform(train[FEATURE_COLUMNS]).astype(np.float32)
    x_test = transformer.transform(test[FEATURE_COLUMNS]).astype(np.float32)

    feature_names = list(transformer.get_feature_names_out())

    return Prepared(
        x_train=x_train,
        x_test=x_test,
        y_train_binary=train["is_attack"].to_numpy(dtype=np.int64),
        y_test_binary=test["is_attack"].to_numpy(dtype=np.int64),
        y_train_multi=_multi_labels(train),
        y_test_multi=_multi_labels(test),
        feature_names=feature_names,
        transformer=transformer,
    )
