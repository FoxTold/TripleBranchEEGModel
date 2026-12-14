"""Classification metrics and a printable confusion matrix."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix

from .io import CLASS_NAMES


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int | None = None) -> dict:
    labels = list(range(n_classes)) if n_classes else None
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "per_class_accuracy": (cm.diagonal() / cm.sum(axis=1).clip(min=1)).tolist(),
        "confusion_matrix": cm,
    }


def print_confusion_matrix(cm: np.ndarray, title: str = "Confusion Matrix") -> None:
    cm = np.asarray(cm)
    names = CLASS_NAMES[:len(cm)]
    w = 7
    print(f"\n  {title} (rows=True  cols=Predicted)")
    header = " " * 8 + "".join(f"{n:>{w}}" for n in names) + " | Recall"
    print("  " + header)
    print("  " + "-" * len(header))
    rs, cs = cm.sum(1).clip(min=1), cm.sum(0).clip(min=1)
    for i, n in enumerate(names):
        print(f"  {n:>8}" + "".join(f"{cm[i, j]:>{w}d}" for j in range(len(names)))
              + f" | {cm[i, i] / rs[i] * 100:5.1f}%")
    print("  " + "-" * len(header))
    print(f"  {'Prec':>8}" + "".join(f"{cm[j, j] / cs[j] * 100:>{w - 1}.1f}%"
                                     for j in range(len(names))))
