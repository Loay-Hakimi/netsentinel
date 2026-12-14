"""Evaluation metrics and plots.

All numbers reported here are measured on the held-out NSL-KDD test split; the
README only ever quotes values produced by this module. Plots (confusion
matrix, ROC) are written to ``docs/plots/`` so the repository can show real,
reproducible results.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


@dataclass
class Metrics:
    """Headline metrics for one model on one task."""

    task: str  # "binary" or "multiclass"
    model: str
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    roc_auc: float | None
    per_class_f1: dict[str, float] = field(default_factory=dict)

    def as_row(self) -> str:
        auc = f"{self.roc_auc:.4f}" if self.roc_auc is not None else "—"
        return (
            f"| {self.model} | {self.accuracy:.4f} | {self.precision_macro:.4f} "
            f"| {self.recall_macro:.4f} | {self.f1_macro:.4f} | {auc} |"
        )


def compute_metrics(
    task: str,
    model: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    class_names: list[str],
) -> Metrics:
    """Compute headline + per-class metrics for a set of predictions."""
    roc: float | None = None
    if y_proba is not None:
        try:
            if task == "binary":
                roc = float(roc_auc_score(y_true, y_proba[:, 1]))
            else:
                roc = float(
                    roc_auc_score(
                        y_true, y_proba, multi_class="ovr", average="macro"
                    )
                )
        except ValueError:
            roc = None

    per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
    present = sorted(set(int(v) for v in np.unique(np.concatenate([y_true, y_pred]))))
    per_class_f1 = {
        class_names[i]: float(per_class[j])
        for j, i in enumerate(present)
        if i < len(class_names)
    }

    return Metrics(
        task=task,
        model=model,
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision_macro=float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        recall_macro=float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        f1_macro=float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        roc_auc=roc,
        per_class_f1=per_class_f1,
    )


def metrics_table(rows: list[Metrics]) -> str:
    """Render a markdown table from a list of Metrics."""
    header = (
        "| Model | Accuracy | Precision (macro) | Recall (macro) "
        "| F1 (macro) | ROC-AUC |\n"
        "|-------|----------|-------------------|----------------|"
        "------------|---------|"
    )
    return "\n".join([header, *(m.as_row() for m in rows)])


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    title: str,
    path: str,
) -> None:
    """Save a normalised confusion-matrix heatmap to *path*."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    with np.errstate(all="ignore"):
        cm_norm = cm / cm.sum(axis=1, keepdims=True)
        cm_norm = np.nan_to_num(cm_norm)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(labels, class_names, rotation=45, ha="right")
    ax.set_yticks(labels, class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in labels:
        for j in labels:
            ax.text(
                j, i, f"{cm_norm[i, j]:.2f}",
                ha="center", va="center",
                color="white" if cm_norm[i, j] > 0.5 else "black",
                fontsize=8,
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_roc_binary(
    y_true: np.ndarray, y_proba: np.ndarray, title: str, path: str
) -> None:
    """Save a binary ROC curve to *path*."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fpr, tpr, _ = roc_curve(y_true, y_proba[:, 1])
    auc = roc_auc_score(y_true, y_proba[:, 1])

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
