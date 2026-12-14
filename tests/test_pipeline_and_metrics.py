"""Tests for metrics and the train/evaluate/predict pipeline (hermetic)."""

from __future__ import annotations

import numpy as np

from netsentinel.evaluate import compute_metrics, metrics_table
from netsentinel.data import load_nsl_kdd
from netsentinel.pipeline import (
    load_bundle,
    save_bundle,
    save_plots,
    train_and_evaluate,
)
from netsentinel.preprocess import prepare
from tests.synthetic import make_dataset_dir


def _prepared(tmp_path):
    data_dir = make_dataset_dir(str(tmp_path / "d"))
    ds = load_nsl_kdd(data_dir=data_dir, download=False)
    return prepare(ds.train, ds.test)


def test_compute_metrics_and_table():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    proba = np.array([[0.9, 0.1], [0.4, 0.6], [0.2, 0.8], [0.3, 0.7]])
    m = compute_metrics("binary", "toy", y_true, y_pred, proba, ["Normal", "Attack"])
    assert 0.0 <= m.accuracy <= 1.0
    assert m.roc_auc is not None
    assert "toy" in metrics_table([m])


def test_random_forest_learns_binary(tmp_path):
    prep = _prepared(tmp_path)
    res = train_and_evaluate("binary", "random_forest", prep)
    # Synthetic data has a clear signal; a real model should clear 0.8 easily.
    assert res.metrics.accuracy > 0.8
    assert res.y_proba is not None and res.y_proba.shape[1] == 2


def test_mlp_runs_multiclass(tmp_path):
    prep = _prepared(tmp_path)
    res = train_and_evaluate("multiclass", "mlp", prep, epochs=3)
    assert res.y_pred.shape[0] == prep.x_test.shape[0]
    assert res.metrics.f1_macro >= 0.0


def test_plots_and_bundle_roundtrip(tmp_path):
    prep = _prepared(tmp_path)
    res = train_and_evaluate("binary", "random_forest", prep)

    plots = save_plots(res, out_dir=str(tmp_path / "plots"))
    assert plots and all(__import__("os").path.exists(p) for p in plots)

    bundle_path = str(tmp_path / "b.joblib")
    save_bundle(res, bundle_path)
    bundle = load_bundle(bundle_path)
    assert bundle["task"] == "binary"
    x = bundle["transformer"].transform(
        load_nsl_kdd(data_dir=str(tmp_path / "d"), download=False).test[
            __import__("netsentinel.data", fromlist=["FEATURE_COLUMNS"]).FEATURE_COLUMNS
        ]
    )
    assert bundle["model"].predict(x.astype(np.float32)).shape[0] > 0
