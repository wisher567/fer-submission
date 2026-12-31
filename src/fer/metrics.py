"""Classification metric calculation utilities for FER2013 evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Compute overall, macro, weighted, and per-class metrics plus confusion matrix.

    Args:
        y_true: Ground-truth integer class labels.
        y_pred: Predicted integer class labels.
        class_names: Ordered class names matching label indices ``0..C-1``.

    Returns:
        JSON-serializable metrics dictionary.
    """
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError(
            f"y_true shape {y_true_arr.shape} does not match y_pred shape {y_pred_arr.shape}."
        )
    if y_true_arr.size == 0:
        raise ValueError("Cannot compute metrics on empty label arrays.")

    if not class_names:
        raise ValueError("class_names must be non-empty.")
    if len(set(class_names)) != len(class_names):
        raise ValueError(f"class_names contains duplicates: {list(class_names)}.")

    labels = list(range(len(class_names)))
    acc = float(accuracy_score(y_true_arr, y_pred_arr))

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average="weighted", zero_division=0
    )
    cls_p, cls_r, cls_f1, cls_support = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average=None, zero_division=0
    )

    per_class: dict[str, dict[str, float | int]] = {}
    for idx, cls_name in enumerate(class_names):
        per_class[str(cls_name)] = {
            "precision": float(cls_p[idx]),
            "recall": float(cls_r[idx]),
            "f1": float(cls_f1[idx]),
            "support": int(cls_support[idx]),
        }

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)

    return {
        "accuracy": acc,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
        "num_samples": int(y_true_arr.size),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def format_metrics_table(metrics: dict[str, Any]) -> str:
    """Format a metrics dictionary as a concise human-readable text table."""
    lines = [
        f"Samples: {metrics['num_samples']}",
        (
            f"Accuracy: {metrics['accuracy'] * 100:.2f}% | "
            f"Macro P: {metrics['macro_precision'] * 100:.2f}% | "
            f"Macro R: {metrics['macro_recall'] * 100:.2f}% | "
            f"Macro F1: {metrics['macro_f1'] * 100:.2f}%"
        ),
        (
            f"Weighted P: {metrics['weighted_precision'] * 100:.2f}% | "
            f"Weighted R: {metrics['weighted_recall'] * 100:.2f}% | "
            f"Weighted F1: {metrics['weighted_f1'] * 100:.2f}%"
        ),
        "",
        f"{'Class':<12} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}",
        "-" * 56,
    ]
    for cls_name, vals in metrics["per_class"].items():
        lines.append(
            f"{cls_name:<12} "
            f"{vals['precision'] * 100:>9.2f}% "
            f"{vals['recall'] * 100:>9.2f}% "
            f"{vals['f1'] * 100:>9.2f}% "
            f"{vals['support']:>10d}"
        )
    return "\n".join(lines)
