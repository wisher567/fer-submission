"""Matplotlib and Seaborn plotting utilities for FER2013 data and experiment results."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from torchvision.datasets import ImageFolder


def _ensure_parent(path: Path | str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def plot_class_distribution(df: pd.DataFrame, save_path: Path | str) -> Path:
    """Plot grouped bar chart of class counts for train_sub, val_sub, and test splits."""
    out = _ensure_parent(save_path)
    classes = df["class"].tolist()
    x = np.arange(len(classes))
    width = 0.26

    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars_train = ax.bar(x - width, df["train_sub"], width, label="Train (sub)", color="#2b6cb0")
    bars_val = ax.bar(x, df["val_sub"], width, label="Validation", color="#dd6b20")
    bars_test = ax.bar(x + width, df["test"], width, label="Test (held-out)", color="#2f855a")

    for bars in (bars_train, bars_val, bars_test):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{int(h)}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_title("FER2013 Class Distribution Across Partitions", fontsize=13, fontweight="bold")
    ax.set_xlabel("Expression Class")
    ax.set_ylabel("Image Count")
    ax.set_xticks(x)
    ax.set_xticklabels([c.capitalize() for c in classes])
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_sample_grid(
    dataset: ImageFolder,
    class_names: Sequence[str],
    save_path: Path | str,
    samples_per_class: int = 4,
    seed: int = 42,
) -> Path:
    """Plot a grayscale sample grid showing representative images from every class."""
    out = _ensure_parent(save_path)
    rng = np.random.default_rng(seed)
    num_classes = len(class_names)

    by_class: dict[int, list[str]] = {idx: [] for idx in range(num_classes)}
    for path, label in dataset.samples:
        by_class[label].append(path)

    fig, axes = plt.subplots(
        num_classes,
        samples_per_class,
        figsize=(samples_per_class * 2.1, num_classes * 1.9),
    )
    if num_classes == 1:
        axes = np.expand_dims(axes, axis=0)
    if samples_per_class == 1:
        axes = np.expand_dims(axes, axis=1)

    for row, cls_name in enumerate(class_names):
        paths = by_class[row]
        if paths:
            chosen = rng.choice(
                len(paths),
                size=min(samples_per_class, len(paths)),
                replace=False,
            )
        else:
            chosen = np.array([], dtype=int)
        for col in range(samples_per_class):
            ax = axes[row, col]
            if col < len(chosen):
                with Image.open(paths[int(chosen[col])]) as img:
                    arr = np.asarray(img.convert("L"))
                ax.imshow(arr, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(cls_name.capitalize(), fontsize=10, fontweight="bold")

    fig.suptitle("FER2013 Sample Grayscale Images (48x48)", fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_training_curves(
    history: dict[str, list[float]],
    title: str,
    save_path: Path | str,
) -> Path:
    """Plot side-by-side training and validation loss/accuracy curves."""
    out = _ensure_parent(save_path)
    epochs = list(range(1, len(history["train_loss"]) + 1))

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4.8))

    ax_loss.plot(epochs, history["train_loss"], label="Train Loss", linewidth=2, color="#2b6cb0")
    ax_loss.plot(epochs, history["val_loss"], label="Val Loss", linewidth=2, color="#dd6b20")
    ax_loss.set_title("Loss Curve")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Cross-Entropy Loss")
    ax_loss.legend()
    ax_loss.grid(alpha=0.3)

    train_acc_pct = [a * 100.0 for a in history["train_acc"]]
    val_acc_pct = [a * 100.0 for a in history["val_acc"]]
    ax_acc.plot(epochs, train_acc_pct, label="Train Accuracy", linewidth=2, color="#2b6cb0")
    ax_acc.plot(epochs, val_acc_pct, label="Val Accuracy", linewidth=2, color="#2f855a")
    ax_acc.set_title("Accuracy Curve")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.legend()
    ax_acc.grid(alpha=0.3)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_confusion_matrix(
    cm: Sequence[Sequence[int]],
    class_names: Sequence[str],
    title: str,
    save_path: Path | str,
) -> Path:
    """Plot confusion matrix heatmap annotated with row-normalized % and raw counts."""
    out = _ensure_parent(save_path)
    cm_arr = np.asarray(cm, dtype=np.int64)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm_arr.astype(np.float64),
        row_sums,
        out=np.zeros_like(cm_arr, dtype=np.float64),
        where=row_sums != 0,
    )

    annot = np.empty_like(cm_arr, dtype=object)
    for r in range(cm_arr.shape[0]):
        for c in range(cm_arr.shape[1]):
            annot[r, c] = f"{cm_norm[r, c] * 100:.1f}%\n({cm_arr[r, c]})"

    labels = [name.capitalize() for name in class_names]
    fig, ax = plt.subplots(figsize=(8.8, 7.2))
    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        vmin=0.0,
        vmax=1.0,
        cbar_kws={"label": "Row-Normalized Recall"},
        ax=ax,
    )
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_ablation_comparison(results_df: pd.DataFrame, save_path: Path | str) -> Path:
    """Plot grouped bar chart comparing validation metrics across ablation experiments."""
    out = _ensure_parent(save_path)
    names = results_df["experiment"].tolist()
    x = np.arange(len(names))
    width = 0.2

    metrics = [
        ("val_accuracy", "Accuracy", "#2b6cb0"),
        ("val_macro_precision", "Macro Precision", "#2f855a"),
        ("val_macro_recall", "Macro Recall", "#dd6b20"),
        ("val_macro_f1", "Macro F1", "#805ad5"),
    ]

    fig, ax = plt.subplots(figsize=(12, 5.8))
    for i, (col, label, color) in enumerate(metrics):
        vals = [v * 100.0 for v in results_df[col].tolist()]
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, vals, width, label=label, color=color)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=6.8,
                rotation=90,
            )

    ax.set_title(
        "Ablation Study: Validation Performance Comparison",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Experiment")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    if results_df.empty:
        raise ValueError("results_df must be non-empty.")
    metric_max = max(float(results_df[col].max()) * 100.0 for col, _, _ in metrics)
    ax.set_ylim(0, min(112.0, metric_max + 18.0))
    ax.legend(ncol=4, loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_val_accuracy_overlay(
    histories: dict[str, dict[str, list[float]]],
    save_path: Path | str,
) -> Path:
    """Plot epoch-by-epoch validation accuracy trajectories for all experiments."""
    out = _ensure_parent(save_path)
    fig, ax = plt.subplots(figsize=(10.5, 5.6))

    for name, history in histories.items():
        epochs = list(range(1, len(history["val_acc"]) + 1))
        val_acc_pct = [a * 100.0 for a in history["val_acc"]]
        ax.plot(epochs, val_acc_pct, linewidth=2, marker="o", markersize=2.5, label=name)

    ax.set_title(
        "Validation Accuracy Trajectories Across Experiments",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Accuracy (%)")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
