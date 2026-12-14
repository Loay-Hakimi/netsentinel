"""End-to-end training / evaluation orchestration.

Ties the pieces together: load NSL-KDD -> preprocess -> fit a model -> evaluate
on the held-out test split -> (optionally) save plots and a reusable bundle.

A "bundle" is the fitted preprocessing transformer plus the trained model plus
the metadata needed to interpret predictions; it is what ``predict`` loads.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np

from .data import CATEGORY_ORDER, load_nsl_kdd
from .evaluate import Metrics, compute_metrics, plot_confusion_matrix, plot_roc_binary
from .models import CLASSICAL_BUILDERS
from .preprocess import Prepared, prepare

BINARY_CLASSES = ["Normal", "Attack"]
MODEL_NAMES = [*CLASSICAL_BUILDERS.keys(), "mlp"]
TASKS = ["binary", "multiclass"]


@dataclass
class TrainResult:
    task: str
    model_name: str
    metrics: Metrics
    train_seconds: float
    model: Any
    prepared: Prepared
    y_pred: np.ndarray
    y_proba: np.ndarray | None


def _class_names(task: str) -> list[str]:
    return BINARY_CLASSES if task == "binary" else CATEGORY_ORDER


def _targets(prepared: Prepared, task: str) -> tuple[np.ndarray, np.ndarray]:
    if task == "binary":
        return prepared.y_train_binary, prepared.y_test_binary
    return prepared.y_train_multi, prepared.y_test_multi


def build_model(model_name: str, task: str, epochs: int = 15, verbose: bool = False):
    """Instantiate a model by name for a given task."""
    num_classes = 2 if task == "binary" else len(CATEGORY_ORDER)
    if model_name in CLASSICAL_BUILDERS:
        return CLASSICAL_BUILDERS[model_name](num_classes)
    if model_name == "mlp":
        from .nn import MLPClassifier

        return MLPClassifier(epochs=epochs, verbose=verbose)
    raise ValueError(f"Unknown model '{model_name}'. Choose from {MODEL_NAMES}.")


def load_prepared(data_dir: str = "data_cache", download: bool = True) -> Prepared:
    ds = load_nsl_kdd(data_dir=data_dir, download=download)
    return prepare(ds.train, ds.test)


def train_and_evaluate(
    task: str,
    model_name: str,
    prepared: Prepared,
    epochs: int = 15,
    verbose: bool = False,
) -> TrainResult:
    """Fit *model_name* on *task* and evaluate on the held-out test split."""
    if task not in TASKS:
        raise ValueError(f"Unknown task '{task}'. Choose from {TASKS}.")

    y_train, y_test = _targets(prepared, task)
    model = build_model(model_name, task, epochs=epochs, verbose=verbose)

    start = time.perf_counter()
    model.fit(prepared.x_train, y_train)
    train_seconds = time.perf_counter() - start

    y_pred = model.predict(prepared.x_test)
    y_proba = model.predict_proba(prepared.x_test) if hasattr(model, "predict_proba") else None

    metrics = compute_metrics(task, model_name, y_test, y_pred, y_proba, _class_names(task))
    return TrainResult(
        task=task,
        model_name=model_name,
        metrics=metrics,
        train_seconds=train_seconds,
        model=model,
        prepared=prepared,
        y_pred=y_pred,
        y_proba=y_proba,
    )


def save_plots(result: TrainResult, out_dir: str = "docs/plots") -> list[str]:
    """Write confusion matrix (+ ROC for binary) for a result; return paths."""
    _, y_test = _targets(result.prepared, result.task)
    names = _class_names(result.task)
    tag = f"{result.task}_{result.model_name}"
    paths: list[str] = []

    cm_path = os.path.join(out_dir, f"cm_{tag}.png")
    plot_confusion_matrix(
        y_test, result.y_pred, names,
        f"{result.model_name} — {result.task} confusion matrix", cm_path,
    )
    paths.append(cm_path)

    if result.task == "binary" and result.y_proba is not None:
        roc_path = os.path.join(out_dir, f"roc_{tag}.png")
        plot_roc_binary(y_test, result.y_proba, f"{result.model_name} — ROC", roc_path)
        paths.append(roc_path)
    return paths


def save_bundle(result: TrainResult, path: str) -> None:
    """Persist transformer + model + metadata for later predict/evaluate."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    joblib.dump(
        {
            "transformer": result.prepared.transformer,
            "model": result.model,
            "task": result.task,
            "model_name": result.model_name,
            "class_names": _class_names(result.task),
        },
        path,
    )


def load_bundle(path: str) -> dict:
    return joblib.load(path)
