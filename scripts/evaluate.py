"""Evaluate saved FER2013 checkpoint(s) on the validation or held-out test set."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from fer.data import build_dataloaders, build_test_loader
from fer.metrics import format_metrics_table
from fer.seed import get_device
from fer.trainer import evaluate_model, load_checkpoint, sanitize_experiment_name
from fer.visualization import plot_confusion_matrix


def parse_args() -> argparse.Namespace:
    default_workers = 0 if sys.platform == "win32" else 2
    parser = argparse.ArgumentParser(
        description="Evaluate trained FER2013 checkpoint on validation or held-out test set."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/checkpoints/best_model.pt"),
        help="Path to checkpoint .pt file.",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Path to FER2013 root.")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs"), help="Directory for outputs."
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["val", "test"],
        help="Dataset split to evaluate.",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Evaluation batch size.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Seed matching splits.json (val).")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=default_workers,
        help="DataLoader worker processes (default: 0 on Windows, 2 elsewhere).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Compute device.",
    )
    parser.add_argument(
        "--compare-baseline",
        action="store_true",
        help="Also evaluate outputs/checkpoints/baseline_best.pt side by side.",
    )
    parser.add_argument(
        "--baseline-checkpoint",
        type=Path,
        default=Path("outputs/checkpoints/baseline_best.pt"),
        help="Baseline checkpoint path when using --compare-baseline.",
    )
    return parser.parse_args()


def _get_eval_loader(
    data_dir: Path,
    output_dir: Path,
    split: str,
    batch_size: int,
    img_size: int,
    val_ratio: float,
    seed: int,
    num_workers: int,
    device: torch.device,
) -> tuple[DataLoader[tuple[torch.Tensor, int]], list[str]]:
    pin_memory = device.type == "cuda"
    if split == "test":
        return build_test_loader(
            data_dir=data_dir,
            batch_size=batch_size,
            img_size=img_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    split_file = output_dir / "splits.json"
    if not split_file.is_file():
        raise FileNotFoundError(
            f"Validation split file '{split_file}' not found. "
            "Run inspect_data.py or train.py first to avoid leaking training images."
        )
    bundle = build_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        img_size=img_size,
        augment=False,
        val_ratio=val_ratio,
        seed=seed,
        num_workers=num_workers,
        split_file=split_file,
        pin_memory=pin_memory,
    )
    return bundle.val_loader, bundle.class_names


def _evaluate_loaded(
    model: nn.Module,
    metadata: dict[str, Any],
    ckpt_path: Path,
    loader: DataLoader[tuple[torch.Tensor, int]],
    data_class_names: list[str],
    output_dir: Path,
    split: str,
    device: torch.device,
    artifact_stem: str,
) -> dict[str, Any]:
    class_names = list(metadata["class_names"])
    if data_class_names != class_names:
        raise ValueError(
            f"Checkpoint classes {class_names} do not match dataset classes {data_class_names}."
        )

    criterion = nn.CrossEntropyLoss()
    avg_loss, metrics, _, _ = evaluate_model(model, loader, criterion, device, class_names)
    metrics["loss"] = avg_loss
    metrics["split"] = split
    metrics["experiment"] = str(metadata.get("experiment_name", ckpt_path.stem))
    metrics["checkpoint"] = str(ckpt_path)

    metrics_dir = output_dir / "metrics"
    plots_dir = output_dir / "plots"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    json_path = metrics_dir / f"{artifact_stem}_{split}_metrics.json"
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    cm_path = plots_dir / f"{artifact_stem}_{split}_confusion_matrix.png"
    plot_confusion_matrix(
        cm=metrics["confusion_matrix"],
        class_names=class_names,
        title=f"{artifact_stem} ({split.upper()} Set) Confusion Matrix",
        save_path=cm_path,
    )

    print(f"\n=== {artifact_stem} ({split.upper()} Set) | Loss: {avg_loss:.4f} ===")
    print(format_metrics_table(metrics))
    print(f"Saved metrics: {json_path}")
    print(f"Saved matrix : {cm_path}")
    return metrics


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    print(f"Using device: {device}")

    primary_model, primary_meta = load_checkpoint(args.checkpoint, device=device)
    primary_name = sanitize_experiment_name(
        str(primary_meta.get("experiment_name", args.checkpoint.stem))
    )
    img_size = int(primary_meta["img_size"])

    loader, data_class_names = _get_eval_loader(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        split=args.split,
        batch_size=args.batch_size,
        img_size=img_size,
        val_ratio=args.val_ratio,
        seed=args.seed,
        num_workers=args.num_workers,
        device=device,
    )

    if not args.compare_baseline:
        _evaluate_loaded(
            model=primary_model,
            metadata=primary_meta,
            ckpt_path=args.checkpoint,
            loader=loader,
            data_class_names=data_class_names,
            output_dir=args.output_dir,
            split=args.split,
            device=device,
            artifact_stem=primary_name,
        )
        return

    base_model, base_meta = load_checkpoint(args.baseline_checkpoint, device=device)
    base_name = sanitize_experiment_name(
        str(base_meta.get("experiment_name", args.baseline_checkpoint.stem))
    )
    base_img_size = int(base_meta["img_size"])

    if base_img_size == img_size:
        base_loader, base_classes = loader, data_class_names
    else:
        base_loader, base_classes = _get_eval_loader(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            split=args.split,
            batch_size=args.batch_size,
            img_size=base_img_size,
            val_ratio=args.val_ratio,
            seed=args.seed,
            num_workers=args.num_workers,
            device=device,
        )

    primary_stem = f"{primary_name}_candidate" if primary_name == base_name else primary_name
    base_stem = f"{base_name}_baseline" if primary_name == base_name else base_name

    primary = _evaluate_loaded(
        model=primary_model,
        metadata=primary_meta,
        ckpt_path=args.checkpoint,
        loader=loader,
        data_class_names=data_class_names,
        output_dir=args.output_dir,
        split=args.split,
        device=device,
        artifact_stem=primary_stem,
    )
    baseline = _evaluate_loaded(
        model=base_model,
        metadata=base_meta,
        ckpt_path=args.baseline_checkpoint,
        loader=base_loader,
        data_class_names=base_classes,
        output_dir=args.output_dir,
        split=args.split,
        device=device,
        artifact_stem=base_stem,
    )

    rows = []
    for label, entry in ((base_stem, baseline), (primary_stem, primary)):
        rows.append(
            {
                "experiment": label,
                "split": args.split,
                "loss": round(entry["loss"], 4),
                "accuracy": round(entry["accuracy"] * 100.0, 2),
                "macro_precision": round(entry["macro_precision"] * 100.0, 2),
                "macro_recall": round(entry["macro_recall"] * 100.0, 2),
                "macro_f1": round(entry["macro_f1"] * 100.0, 2),
                "weighted_f1": round(entry["weighted_f1"] * 100.0, 2),
            }
        )
    comp_df = pd.DataFrame(rows)
    comp_path = args.output_dir / "metrics" / f"{args.split}_comparison.csv"
    comp_df.to_csv(comp_path, index=False)

    delta_acc = (primary["accuracy"] - baseline["accuracy"]) * 100.0
    delta_f1 = (primary["macro_f1"] - baseline["macro_f1"]) * 100.0
    print(f"\n=== Side-by-Side Comparison ({args.split.upper()}) ===")
    print(comp_df.to_string(index=False))
    print(f"Delta vs baseline -> Accuracy: {delta_acc:+.2f} pp | Macro F1: {delta_f1:+.2f} pp")
    print(f"Saved comparison: {comp_path}")


if __name__ == "__main__":
    main()
