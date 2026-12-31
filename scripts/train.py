"""Tasks 1 & 2 CLI: Train baseline CNN or run the controlled ablation study suite."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from fer.config import ABLATION_EXPERIMENTS
from fer.seed import get_device
from fer.trainer import merge_and_select_best, run_ablation_suite, run_experiment


def parse_args() -> argparse.Namespace:
    default_workers = 0 if sys.platform == "win32" else 2
    parser = argparse.ArgumentParser(
        description="Train FER2013 baseline CNN or run controlled ablation experiments."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Path to FER2013 root.")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs"), help="Directory for outputs."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--exp",
        type=str,
        choices=list(ABLATION_EXPERIMENTS.keys()),
        help="Run a single named experiment.",
    )
    group.add_argument(
        "--exps",
        nargs="+",
        choices=list(ABLATION_EXPERIMENTS.keys()),
        help="Run a custom subset of experiments as an ablation suite.",
    )
    group.add_argument(
        "--all",
        action="store_true",
        help="Run the full baseline + ablation study suite.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split ratio.")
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
        "--update-best",
        action="store_true",
        help="Merge a single --exp run into ablation_results and promote best_model.pt if higher.",
    )
    parser.add_argument("--progress", action="store_true", help="Show per-batch progress bar.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    device = get_device(args.device)
    print(f"Using device: {device}")

    if args.all or args.exps:
        selected = None if args.all else args.exps
        results_df = run_ablation_suite(
            experiment_names=selected,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            device=device,
            epochs_override=args.epochs,
            batch_size_override=args.batch_size,
            val_ratio=args.val_ratio,
            num_workers=args.num_workers,
            show_progress=args.progress,
        )
        print("\n=== Ablation Study Summary (Ranked by Validation Accuracy) ===")
        cols = [
            "experiment",
            "best_epoch",
            "val_accuracy",
            "val_macro_precision",
            "val_macro_recall",
            "val_macro_f1",
            "delta_vs_baseline_pct",
        ]
        print(results_df[cols].to_string(index=False))
        print(f"\nBest model copied to: {args.output_dir / 'checkpoints' / 'best_model.pt'}")
        return

    exp_name = args.exp or "baseline"
    cfg = ABLATION_EXPERIMENTS[exp_name].with_overrides(
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    summary = run_experiment(
        exp_config=cfg,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        device=device,
        val_ratio=args.val_ratio,
        num_workers=args.num_workers,
        show_progress=args.progress,
    )
    print("\n=== Experiment Summary ===")
    for key, val in summary.items():
        print(f"{key}: {val}")

    if args.update_best:
        promoted = merge_and_select_best(summary, output_dir=args.output_dir)
        status = (
            "PROMOTED to outputs/checkpoints/best_model.pt" if promoted else "kept existing best"
        )
        print(f"\nAblation table updated ({status}).")


if __name__ == "__main__":
    main()
