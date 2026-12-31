"""Training, evaluation, checkpointing, and controlled ablation suite runner."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from fer.config import ABLATION_EXPERIMENTS, ExperimentConfig, ModelConfig
from fer.data import build_dataloaders, compute_class_weights
from fer.metrics import compute_classification_metrics
from fer.models import build_model, count_parameters
from fer.seed import set_seed
from fer.visualization import (
    plot_ablation_comparison,
    plot_confusion_matrix,
    plot_training_curves,
    plot_val_accuracy_overlay,
)

logger = logging.getLogger(__name__)
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_REQUIRED_CKPT_KEYS: frozenset[str] = frozenset(
    {"model_state_dict", "model_config", "class_names", "img_size"}
)


def sanitize_experiment_name(name: str) -> str:
    """Validate an experiment name is safe to use as a filename stem."""
    if not _SAFE_NAME_RE.match(name):
        raise ValueError(
            f"Invalid experiment name '{name}'. Use only letters, digits, '_' and '-'."
        )
    return name


def _build_optimizer(model: nn.Module, config: ExperimentConfig) -> torch.optim.Optimizer:
    if config.optimizer == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
    if config.optimizer == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
    if config.optimizer == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=config.learning_rate,
            momentum=0.9,
            nesterov=True,
            weight_decay=config.weight_decay,
        )
    raise ValueError(f"Unsupported optimizer '{config.optimizer}'.")


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    config: ExperimentConfig,
) -> torch.optim.lr_scheduler.LRScheduler | torch.optim.lr_scheduler.ReduceLROnPlateau | None:
    if config.scheduler == "none":
        return None
    if config.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config.epochs,
            eta_min=config.learning_rate * 0.01,
        )
    if config.scheduler == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=4,
        )
    raise ValueError(f"Unsupported scheduler '{config.scheduler}'.")


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader[tuple[torch.Tensor, int]],
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
    show_progress: bool = False,
) -> tuple[float, float]:
    """Run one training epoch and return ``(avg_loss, accuracy)``."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    iterator = tqdm(dataloader, desc="Train", leave=False) if show_progress else dataloader
    use_amp = scaler is not None and device.type == "cuda"

    for data, target in iterator:
        data = data.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if use_amp and scaler is not None:
            with torch.amp.autocast("cuda"):
                logits = model(data)
                loss = criterion(logits, target)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(data)
            loss = criterion(logits, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        batch_size = int(target.size(0))
        total_loss += float(loss.item()) * batch_size
        correct += int((logits.argmax(dim=1) == target).sum().item())
        total += batch_size

    if total == 0:
        raise ValueError("Training dataloader yielded zero samples.")
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader[tuple[torch.Tensor, int]],
    criterion: nn.Module,
    device: torch.device,
    class_names: Sequence[str],
) -> tuple[float, dict[str, Any], list[int], list[int]]:
    """Evaluate a model without gradients and return loss, metrics dict, y_true, y_pred."""
    model.eval()
    total_loss = 0.0
    total = 0
    all_targets: list[int] = []
    all_preds: list[int] = []

    for data, target in dataloader:
        data = data.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        logits = model(data)
        loss = criterion(logits, target)
        preds = logits.argmax(dim=1)

        batch_size = int(target.size(0))
        total_loss += float(loss.item()) * batch_size
        total += batch_size
        all_targets.extend(target.cpu().tolist())
        all_preds.extend(preds.cpu().tolist())

    if total == 0:
        raise ValueError("Evaluation dataloader yielded zero samples.")

    metrics = compute_classification_metrics(all_targets, all_preds, class_names)
    return total_loss / total, metrics, all_targets, all_preds


def save_checkpoint(
    path: Path | str,
    model: nn.Module,
    model_config: ModelConfig,
    class_names: Sequence[str],
    experiment_name: str,
    epoch: int,
    best_val_acc: float,
    best_val_macro_f1: float,
) -> Path:
    """Atomically save a self-contained checkpoint with weights, config, and class metadata."""
    safe_name = sanitize_experiment_name(experiment_name)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "model_config": model_config.to_dict(),
        "class_names": [str(c) for c in class_names],
        "img_size": int(model_config.img_size),
        "experiment_name": safe_name,
        "epoch": int(epoch),
        "best_val_acc": float(best_val_acc),
        "best_val_macro_f1": float(best_val_macro_f1),
    }
    fd, tmp_name = tempfile.mkstemp(dir=out.parent, suffix=".tmp")
    os.close(fd)
    try:
        torch.save(payload, tmp_name)
        os.replace(tmp_name, out)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return out


def load_checkpoint(
    path: Path | str,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    """Safely load a checkpoint with ``weights_only=True`` and reconstruct its CNN model."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: '{ckpt_path}'.")

    payload = torch.load(ckpt_path, map_location=device, weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid checkpoint format in '{ckpt_path}': expected dict.")
    missing = sorted(_REQUIRED_CKPT_KEYS - payload.keys())
    if missing:
        raise ValueError(f"Checkpoint '{ckpt_path}' is missing required keys: {missing}.")

    model_config = ModelConfig.from_dict(payload["model_config"])
    model = build_model(model_config).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload


def run_experiment(
    exp_config: ExperimentConfig,
    data_dir: Path | str,
    output_dir: Path | str,
    device: torch.device,
    val_ratio: float = 0.15,
    num_workers: int = 0,
    show_progress: bool = False,
) -> dict[str, Any]:
    """Train and validate a single controlled experiment and persist all artifacts."""
    safe_name = sanitize_experiment_name(exp_config.name)
    out_root = Path(output_dir)
    ckpt_dir = out_root / "checkpoints"
    history_dir = out_root / "history"
    metrics_dir = out_root / "metrics"
    plots_dir = out_root / "plots"
    split_file = out_root / "splits.json"
    for directory in (ckpt_dir, history_dir, metrics_dir, plots_dir):
        directory.mkdir(parents=True, exist_ok=True)

    set_seed(exp_config.seed, deterministic=True)

    data_bundle = build_dataloaders(
        data_dir=data_dir,
        batch_size=exp_config.batch_size,
        img_size=exp_config.model.img_size,
        augment=exp_config.use_augmentation,
        strong_augment=exp_config.strong_augmentation,
        val_ratio=val_ratio,
        seed=exp_config.seed,
        num_workers=num_workers,
        split_file=split_file,
        pin_memory=(device.type == "cuda"),
        preload=True,
    )

    class_names = data_bundle.class_names
    model_cfg = exp_config.model
    if len(class_names) != model_cfg.num_classes:
        model_cfg = ModelConfig(
            arch=model_cfg.arch,
            channels=model_cfg.channels,
            use_batchnorm=model_cfg.use_batchnorm,
            dropout=model_cfg.dropout,
            fc_hidden=model_cfg.fc_hidden,
            num_classes=len(class_names),
            img_size=model_cfg.img_size,
        )

    model = build_model(model_cfg).to(device)
    param_count = count_parameters(model)

    class_weights = compute_class_weights(
        targets=data_bundle.train_targets,
        num_classes=len(class_names),
        mode=exp_config.class_weight_mode,
    )
    if class_weights is not None:
        class_weights = class_weights.to(device)

    train_criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=exp_config.label_smoothing,
    )
    eval_criterion = nn.CrossEntropyLoss()

    optimizer = _build_optimizer(model, exp_config)
    scheduler = _build_scheduler(optimizer, exp_config)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_macro_f1": [],
        "lr": [],
    }

    best_key: tuple[float, float] = (-1.0, -1.0)
    best_epoch = 0
    best_val_metrics: dict[str, Any] = {}
    ckpt_path = ckpt_dir / f"{safe_name}_best.pt"

    start_time = time.perf_counter()
    for epoch in range(1, exp_config.epochs + 1):
        current_lr = float(optimizer.param_groups[0]["lr"])
        train_loss, train_acc = train_one_epoch(
            model=model,
            dataloader=data_bundle.train_loader,
            optimizer=optimizer,
            criterion=train_criterion,
            device=device,
            scaler=scaler,
            show_progress=show_progress,
        )
        val_loss, val_metrics, _, _ = evaluate_model(
            model=model,
            dataloader=data_bundle.val_loader,
            criterion=eval_criterion,
            device=device,
            class_names=class_names,
        )

        val_acc = float(val_metrics["accuracy"])
        val_f1 = float(val_metrics["macro_f1"])

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_macro_f1"].append(val_f1)
        history["lr"].append(current_lr)

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_acc)
            else:
                scheduler.step()

        candidate_key = (val_acc, val_f1)
        if candidate_key > best_key:
            best_key = candidate_key
            best_epoch = epoch
            best_val_metrics = val_metrics
            save_checkpoint(
                path=ckpt_path,
                model=model,
                model_config=model_cfg,
                class_names=class_names,
                experiment_name=exp_config.name,
                epoch=best_epoch,
                best_val_acc=val_acc,
                best_val_macro_f1=val_f1,
            )

        logger.info(
            "[%s] Epoch %02d/%02d | lr=%.2e | train_loss=%.4f train_acc=%.2f%% | "
            "val_loss=%.4f val_acc=%.2f%% val_f1=%.2f%%",
            safe_name,
            epoch,
            exp_config.epochs,
            current_lr,
            train_loss,
            train_acc * 100,
            val_loss,
            val_acc * 100,
            val_f1 * 100,
        )

    elapsed_sec = time.perf_counter() - start_time

    effective_cfg = replace(exp_config, model=model_cfg)
    history_path = history_dir / f"{safe_name}.json"
    with history_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "config": effective_cfg.to_dict(),
                "best_epoch": best_epoch,
                "elapsed_sec": round(elapsed_sec, 2),
                "history": history,
            },
            fh,
            indent=2,
        )

    metrics_path = metrics_dir / f"{safe_name}_val_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(best_val_metrics, fh, indent=2)

    plot_training_curves(
        history=history,
        title=f"{safe_name}: Training & Validation Curves",
        save_path=plots_dir / f"{safe_name}_curves.png",
    )
    plot_confusion_matrix(
        cm=best_val_metrics["confusion_matrix"],
        class_names=class_names,
        title=f"{safe_name}: Validation Confusion Matrix (Epoch {best_epoch})",
        save_path=plots_dir / f"{safe_name}_val_confusion_matrix.png",
    )

    return {
        "experiment": exp_config.name,
        "description": exp_config.description,
        "arch": model_cfg.arch,
        "params": param_count,
        "best_epoch": best_epoch,
        "val_accuracy": float(best_val_metrics["accuracy"]),
        "val_macro_precision": float(best_val_metrics["macro_precision"]),
        "val_macro_recall": float(best_val_metrics["macro_recall"]),
        "val_macro_f1": float(best_val_metrics["macro_f1"]),
        "val_weighted_f1": float(best_val_metrics["weighted_f1"]),
        "elapsed_sec": round(elapsed_sec, 2),
        "checkpoint": str(ckpt_path),
    }


def run_ablation_suite(
    experiment_names: Sequence[str] | None,
    data_dir: Path | str,
    output_dir: Path | str,
    device: torch.device,
    epochs_override: int | None = None,
    batch_size_override: int | None = None,
    val_ratio: float = 0.15,
    num_workers: int = 0,
    show_progress: bool = False,
) -> pd.DataFrame:
    """Run controlled ablation experiments and select the best checkpoint by validation score."""
    if experiment_names is None:
        names = list(ABLATION_EXPERIMENTS.keys())
    else:
        names = list(experiment_names)
        if not names:
            raise ValueError("experiment_names must be non-empty when explicitly provided.")
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate experiment names are not allowed: {names}.")
    unknown = [n for n in names if n not in ABLATION_EXPERIMENTS]
    if unknown:
        raise ValueError(
            f"Unknown experiment(s): {unknown}. Available: {list(ABLATION_EXPERIMENTS.keys())}"
        )

    out_root = Path(output_dir)
    rows: list[dict[str, Any]] = []
    histories: dict[str, dict[str, list[float]]] = {}

    for name in names:
        cfg = ABLATION_EXPERIMENTS[name].with_overrides(
            epochs=epochs_override,
            batch_size=batch_size_override,
        )
        logger.info("=== Running %s: %s ===", cfg.name, cfg.description)
        summary = run_experiment(
            exp_config=cfg,
            data_dir=data_dir,
            output_dir=out_root,
            device=device,
            val_ratio=val_ratio,
            num_workers=num_workers,
            show_progress=show_progress,
        )
        rows.append(summary)

        with (out_root / "history" / f"{name}.json").open("r", encoding="utf-8") as fh:
            histories[name] = json.load(fh)["history"]

    results_df = pd.DataFrame(rows)
    baseline_rows = results_df[results_df["experiment"] == "baseline"]
    if not baseline_rows.empty:
        base_acc = float(baseline_rows.iloc[0]["val_accuracy"])
        results_df["delta_vs_baseline_pct"] = (results_df["val_accuracy"] - base_acc) * 100.0
    else:
        results_df["delta_vs_baseline_pct"] = float("nan")

    results_df = results_df.sort_values(
        by=["val_accuracy", "val_macro_f1"],
        ascending=[False, False],
    ).reset_index(drop=True)

    results_df.to_csv(out_root / "ablation_results.csv", index=False)

    md_cols = [
        "experiment",
        "params",
        "best_epoch",
        "val_accuracy",
        "val_macro_precision",
        "val_macro_recall",
        "val_macro_f1",
        "delta_vs_baseline_pct",
        "elapsed_sec",
    ]
    md_df = results_df[md_cols].copy()
    for col in ("val_accuracy", "val_macro_precision", "val_macro_recall", "val_macro_f1"):
        md_df[col] = md_df[col].map(lambda v: f"{v * 100:.2f}%")
    md_df["delta_vs_baseline_pct"] = md_df["delta_vs_baseline_pct"].map(
        lambda v: "N/A" if pd.isna(v) else f"{v:+.2f} pp"
    )
    with (out_root / "ablation_results.md").open("w", encoding="utf-8") as fh:
        fh.write("# FER2013 Ablation Study Results (Validation Set)\n\n")
        header = "| " + " | ".join(md_df.columns) + " |\n"
        sep = "| " + " | ".join(["---"] * len(md_df.columns)) + " |\n"
        fh.write(header)
        fh.write(sep)
        for _, row in md_df.iterrows():
            fh.write("| " + " | ".join(str(row[c]) for c in md_df.columns) + " |\n")

    best_row = results_df.iloc[0].to_dict()
    best_model_dst = out_root / "checkpoints" / "best_model.pt"
    best_model_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_row["checkpoint"], best_model_dst)

    with (out_root / "best_model_info.json").open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "selected_experiment": best_row["experiment"],
                "val_accuracy": best_row["val_accuracy"],
                "val_macro_f1": best_row["val_macro_f1"],
                "best_epoch": int(best_row["best_epoch"]),
                "checkpoint_path": str(best_model_dst),
                "source_checkpoint": best_row["checkpoint"],
            },
            fh,
            indent=2,
        )

    plot_ablation_comparison(
        results_df=results_df,
        save_path=out_root / "plots" / "ablation_comparison.png",
    )
    plot_val_accuracy_overlay(
        histories=histories,
        save_path=out_root / "plots" / "ablation_val_curves.png",
    )
    return results_df


def merge_and_select_best(
    new_summary: dict[str, Any],
    output_dir: Path | str,
) -> bool:
    """Merge a single experiment summary into ablation artifacts and promote if best.

    Returns:
        ``True`` if ``new_summary`` became the new ``best_model.pt``.
    """
    out_root = Path(output_dir)
    csv_path = out_root / "ablation_results.csv"

    if csv_path.is_file():
        existing_df = pd.read_csv(csv_path)
        existing_df = existing_df[existing_df["experiment"] != new_summary["experiment"]]
        results_df = pd.concat([existing_df, pd.DataFrame([new_summary])], ignore_index=True)
    else:
        results_df = pd.DataFrame([new_summary])

    baseline_rows = results_df[results_df["experiment"] == "baseline"]
    if not baseline_rows.empty:
        base_acc = float(baseline_rows.iloc[0]["val_accuracy"])
        results_df["delta_vs_baseline_pct"] = (results_df["val_accuracy"] - base_acc) * 100.0
    else:
        results_df["delta_vs_baseline_pct"] = float("nan")

    results_df = results_df.sort_values(
        by=["val_accuracy", "val_macro_f1"],
        ascending=[False, False],
    ).reset_index(drop=True)
    results_df.to_csv(csv_path, index=False)

    md_cols = [
        "experiment",
        "params",
        "best_epoch",
        "val_accuracy",
        "val_macro_precision",
        "val_macro_recall",
        "val_macro_f1",
        "delta_vs_baseline_pct",
        "elapsed_sec",
    ]
    md_df = results_df[md_cols].copy()
    for col in ("val_accuracy", "val_macro_precision", "val_macro_recall", "val_macro_f1"):
        md_df[col] = md_df[col].map(lambda v: f"{v * 100:.2f}%")
    md_df["delta_vs_baseline_pct"] = md_df["delta_vs_baseline_pct"].map(
        lambda v: "N/A" if pd.isna(v) else f"{v:+.2f} pp"
    )
    with (out_root / "ablation_results.md").open("w", encoding="utf-8") as fh:
        fh.write("# FER2013 Ablation Study Results (Validation Set)\n\n")
        fh.write("| " + " | ".join(md_df.columns) + " |\n")
        fh.write("| " + " | ".join(["---"] * len(md_df.columns)) + " |\n")
        for _, row in md_df.iterrows():
            fh.write("| " + " | ".join(str(row[c]) for c in md_df.columns) + " |\n")

    histories: dict[str, dict[str, list[float]]] = {}
    for exp_name in results_df["experiment"].tolist():
        hist_file = out_root / "history" / f"{exp_name}.json"
        if hist_file.is_file():
            with hist_file.open("r", encoding="utf-8") as fh:
                histories[exp_name] = json.load(fh)["history"]

    plot_ablation_comparison(
        results_df=results_df,
        save_path=out_root / "plots" / "ablation_comparison.png",
    )
    if histories:
        plot_val_accuracy_overlay(
            histories=histories,
            save_path=out_root / "plots" / "ablation_val_curves.png",
        )

    best_row = results_df.iloc[0].to_dict()
    promoted = str(best_row["experiment"]) == str(new_summary["experiment"])
    if promoted:
        best_model_dst = out_root / "checkpoints" / "best_model.pt"
        best_model_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_row["checkpoint"], best_model_dst)
        with (out_root / "best_model_info.json").open("w", encoding="utf-8") as fh:
            json.dump(
                {
                    "selected_experiment": best_row["experiment"],
                    "val_accuracy": float(best_row["val_accuracy"]),
                    "val_macro_f1": float(best_row["val_macro_f1"]),
                    "best_epoch": int(best_row["best_epoch"]),
                    "checkpoint_path": str(best_model_dst),
                    "source_checkpoint": best_row["checkpoint"],
                },
                fh,
                indent=2,
            )
    return promoted
