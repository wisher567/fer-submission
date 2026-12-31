"""Task 1 helper: Inspect FER2013 dataset structure, class distribution, and sample images."""

from __future__ import annotations

import argparse
from pathlib import Path

from torchvision.datasets import ImageFolder

from fer.data import get_class_distribution, validate_dataset_dir
from fer.visualization import plot_class_distribution, plot_sample_grid


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate FER2013 folders, print class distribution, and generate EDA plots."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Path to FER2013 root.")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs"), help="Directory for CSV and plots."
    )
    parser.add_argument(
        "--val-ratio", type=float, default=0.15, help="Stratified validation ratio from train/."
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split creation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_dir, test_dir = validate_dataset_dir(args.data_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    split_file = args.output_dir / "splits.json"

    df = get_class_distribution(
        data_dir=args.data_dir,
        val_ratio=args.val_ratio,
        seed=args.seed,
        split_file=split_file,
    )

    csv_path = args.output_dir / "class_distribution.csv"
    df.to_csv(csv_path, index=False)

    print(f"Train folder: {train_dir}")
    print(f"Test folder : {test_dir}")
    print(f"Split file  : {split_file}")
    print("\nClass Distribution:")
    print(df.to_string(index=False))
    print(
        f"\nTotals -> train_sub: {df['train_sub'].sum()} | "
        f"val_sub: {df['val_sub'].sum()} | "
        f"train_total: {df['train_total'].sum()} | "
        f"test: {df['test'].sum()}"
    )

    dist_plot = plot_class_distribution(df, args.output_dir / "plots" / "class_distribution.png")
    base_train = ImageFolder(root=str(train_dir))
    grid_plot = plot_sample_grid(
        dataset=base_train,
        class_names=base_train.classes,
        save_path=args.output_dir / "plots" / "sample_grid.png",
        samples_per_class=4,
        seed=args.seed,
    )
    print(f"\nSaved CSV       : {csv_path}")
    print(f"Saved chart     : {dist_plot}")
    print(f"Saved sample grid: {grid_plot}")


if __name__ == "__main__":
    main()
