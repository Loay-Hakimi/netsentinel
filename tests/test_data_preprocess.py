"""Tests for data loading and preprocessing (hermetic — no network)."""

from __future__ import annotations

import numpy as np

from netsentinel.data import CATEGORY_ORDER, RAW_COLUMNS, load_nsl_kdd
from netsentinel.preprocess import NUMERIC_COLUMNS, prepare
from tests.synthetic import make_dataset_dir


def test_schema_sizes():
    # 41 features + label + difficulty = 43 raw columns.
    assert len(RAW_COLUMNS) == 43
    assert CATEGORY_ORDER == ["Normal", "DoS", "Probe", "R2L", "U2R"]


def test_load_offline_and_category_mapping(tmp_path):
    data_dir = make_dataset_dir(str(tmp_path / "d"))
    ds = load_nsl_kdd(data_dir=data_dir, download=False)

    # 5 labels x 60 rows (train) and x 20 rows (test).
    assert ds.train.shape[0] == 5 * 60
    assert ds.test.shape[0] == 5 * 20

    # Category and binary columns are derived correctly.
    assert set(ds.train["category"].unique()) == set(CATEGORY_ORDER)
    assert ds.train.loc[ds.train["label"] == "normal", "is_attack"].max() == 0
    assert ds.train.loc[ds.train["label"] == "neptune", "is_attack"].min() == 1


def test_prepare_shapes_and_no_nan(tmp_path):
    data_dir = make_dataset_dir(str(tmp_path / "d"))
    ds = load_nsl_kdd(data_dir=data_dir, download=False)
    prep = prepare(ds.train, ds.test)

    # Rows preserved; columns = one-hot(cats) + numeric.
    assert prep.x_train.shape[0] == ds.train.shape[0]
    assert prep.x_test.shape[0] == ds.test.shape[0]
    assert prep.x_train.shape[1] == prep.x_test.shape[1]
    assert prep.x_train.shape[1] > len(NUMERIC_COLUMNS)  # one-hot added columns

    # No NaNs / infs leak through.
    assert np.isfinite(prep.x_train).all()
    assert np.isfinite(prep.x_test).all()

    # Labels are in range for both tasks.
    assert set(np.unique(prep.y_train_binary)) <= {0, 1}
    assert prep.y_train_multi.max() < len(CATEGORY_ORDER)


def test_unknown_test_service_does_not_crash(tmp_path):
    """A service value only present in test must encode to all-zeros, not error."""
    data_dir = make_dataset_dir(str(tmp_path / "d"))
    ds = load_nsl_kdd(data_dir=data_dir, download=False)
    ds.test.loc[ds.test.index[0], "service"] = "a_service_never_seen_in_train"
    prep = prepare(ds.train, ds.test)
    assert np.isfinite(prep.x_test).all()
