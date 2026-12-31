"""Tests for dataset validation, stratified splits, transforms, and class weights."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torchvision.datasets import ImageFolder

from fer.config import FER_CLASSES
from fer.data import (
    build_dataloaders,
    compute_class_weights,
    create_or_load_splits,
    get_class_distribution,
    validate_dataset_dir,
)
from fer.visualization import plot_class_distribution, plot_sample_grid


def test_validate_dataset_dir_success(synthetic_fer_dir: Path) -> None:
    train_dir, test_dir = validate_dataset_dir(synthetic_fer_dir)
    assert train_dir == synthetic_fer_dir / "train"
    assert test_dir == synthetic_fer_dir / "test"


def test_validate_dataset_dir_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="FER2013 dataset not found"):
        validate_dataset_dir(tmp_path / "missing")


def test_validate_dataset_dir_mismatch_raises(tmp_path: Path) -> None:
    (tmp_path / "train" / "angry").mkdir(parents=True)
    (tmp_path / "test" / "happy").mkdir(parents=True)
    with pytest.raises(ValueError, match="mismatch"):
        validate_dataset_dir(tmp_path)


def test_validate_dataset_dir_empty_folder_raises(tmp_path: Path) -> None:
    (tmp_path / "train" / "angry").mkdir(parents=True)
    (tmp_path / "test" / "angry").mkdir(parents=True)
    with pytest.raises(ValueError, match="Empty class folder"):
        validate_dataset_dir(tmp_path)


def test_create_or_load_splits_deterministic_and_persisted(tmp_path: Path) -> None:
    targets = [i % 7 for i in range(70)]
    split_file = tmp_path / "splits.json"

    train_a, val_a = create_or_load_splits(targets, val_ratio=0.2, seed=42, split_file=split_file)
    assert split_file.is_file()
    assert len(set(train_a).intersection(val_a)) == 0
    assert len(train_a) + len(val_a) == len(targets)

    train_b, val_b = create_or_load_splits(targets, val_ratio=0.2, seed=42, split_file=split_file)
    assert train_a == train_b
    assert val_a == val_b

    with pytest.raises(ValueError, match="does not match"):
        create_or_load_splits(targets, val_ratio=0.2, seed=99, split_file=split_file)

    train_c, val_c = create_or_load_splits(
        targets, val_ratio=0.2, seed=99, split_file=split_file, overwrite=True
    )
    assert train_c != train_a or val_c != val_a


def test_compute_class_weights_modes() -> None:
    targets = [0, 0, 0, 0, 1, 1, 2]
    assert compute_class_weights(targets, num_classes=3, mode="none") is None

    balanced = compute_class_weights(targets, num_classes=3, mode="balanced")
    assert balanced is not None
    assert balanced.shape == (3,)
    assert torch.isclose(balanced.mean(), torch.tensor(1.0), atol=1e-5)
    assert balanced[2] > balanced[1] > balanced[0]

    sqrt_bal = compute_class_weights(targets, num_classes=3, mode="sqrt_balanced")
    assert sqrt_bal is not None
    assert torch.isclose(sqrt_bal.mean(), torch.tensor(1.0), atol=1e-5)
    assert sqrt_bal[2] < balanced[2]  # sqrt smoothing moderates extreme weights
    assert sqrt_bal[2] > sqrt_bal[0]

    with pytest.raises(ValueError, match="Unsupported class_weight_mode"):
        compute_class_weights(targets, num_classes=3, mode="invalid")


def test_build_dataloaders_no_augmentation_leakage(synthetic_fer_dir: Path, tmp_path: Path) -> None:
    bundle = build_dataloaders(
        data_dir=synthetic_fer_dir,
        batch_size=8,
        img_size=48,
        augment=True,
        val_ratio=0.25,
        seed=42,
        num_workers=0,
        split_file=tmp_path / "splits.json",
    )
    assert bundle.class_names == sorted(FER_CLASSES)

    train_tfms = [type(t).__name__ for t in bundle.train_loader.dataset.transform.transforms]
    val_tfms = [type(t).__name__ for t in bundle.val_loader.dataset.transform.transforms]
    assert "RandomHorizontalFlip" in train_tfms
    assert "RandomHorizontalFlip" not in val_tfms

    images, labels = next(iter(bundle.train_loader))
    assert images.shape[1:] == (1, 48, 48)
    assert labels.ndim == 1


def test_get_class_distribution_totals(synthetic_fer_dir: Path, tmp_path: Path) -> None:
    df = get_class_distribution(
        data_dir=synthetic_fer_dir,
        val_ratio=0.25,
        seed=42,
        split_file=tmp_path / "splits.json",
    )
    assert len(df) == 7
    assert (df["train_sub"] + df["val_sub"] == df["train_total"]).all()
    assert df["train_total"].sum() == 56
    assert df["test"].sum() == 28


def test_plot_class_distribution_and_sample_grid(synthetic_fer_dir: Path, tmp_path: Path) -> None:
    df = get_class_distribution(
        data_dir=synthetic_fer_dir,
        val_ratio=0.25,
        seed=42,
        split_file=tmp_path / "splits.json",
    )
    dist_path = plot_class_distribution(df, tmp_path / "dist.png")
    assert dist_path.is_file() and dist_path.stat().st_size > 0

    dataset = ImageFolder(root=str(synthetic_fer_dir / "train"))
    grid_path = plot_sample_grid(
        dataset=dataset,
        class_names=dataset.classes,
        save_path=tmp_path / "grid.png",
        samples_per_class=2,
        seed=42,
    )
    assert grid_path.is_file() and grid_path.stat().st_size > 0


def test_build_dataloaders_preload_and_strong_augment(
    synthetic_fer_dir: Path, tmp_path: Path
) -> None:
    bundle = build_dataloaders(
        data_dir=synthetic_fer_dir,
        batch_size=8,
        img_size=48,
        augment=True,
        strong_augment=True,
        val_ratio=0.25,
        seed=42,
        num_workers=0,
        split_file=tmp_path / "splits.json",
        preload=True,
    )
    train_tfms = [type(t).__name__ for t in bundle.train_loader.dataset.transform.transforms]
    assert "ColorJitter" in train_tfms
    assert "RandomResizedCrop" in train_tfms
    images, labels = next(iter(bundle.train_loader))
    assert images.shape[1:] == (1, 48, 48)
    assert labels.ndim == 1
