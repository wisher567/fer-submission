"""FER2013 dataset loading, validation, stratified splitting, and class weighting."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder

from fer.config import ClassWeightMode
from fer.transforms import get_eval_transform, get_train_transform

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff", ".ppm", ".pgm"}
)


@dataclass(frozen=True)
class DataBundle:
    """Packaged PyTorch dataloaders and metadata for a single experiment."""

    train_loader: DataLoader[tuple[torch.Tensor, int]]
    val_loader: DataLoader[tuple[torch.Tensor, int]]
    test_loader: DataLoader[tuple[torch.Tensor, int]]
    class_names: list[str]
    train_targets: list[int]
    val_targets: list[int]
    test_targets: list[int]


class SubsetWithTransform(Dataset[tuple[torch.Tensor, int]]):
    """Wrap an ImageFolder subset with an independent transform pipeline."""

    def __init__(
        self,
        base_dataset: ImageFolder,
        indices: Sequence[int],
        transform: Callable[[Any], Any] | None = None,
    ) -> None:
        self.base_dataset = base_dataset
        self.indices = [int(i) for i in indices]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        sample_idx = self.indices[idx]
        path, target = self.base_dataset.samples[sample_idx]
        image = self.base_dataset.loader(path)
        if self.transform is not None:
            image = self.transform(image)
        return image, target


class InMemorySubset(Dataset[tuple[torch.Tensor, int]]):
    """Preload grayscale subset images once into RAM to eliminate per-epoch disk I/O."""

    def __init__(
        self,
        images: Sequence[np.ndarray],
        targets: Sequence[int],
        transform: Callable[[Any], Any] | None = None,
    ) -> None:
        if len(images) != len(targets):
            raise ValueError("images and targets must have identical length.")
        self.images = list(images)
        self.targets = [int(t) for t in targets]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        pil_img = Image.fromarray(self.images[idx])
        image: Any = self.transform(pil_img) if self.transform is not None else pil_img
        return image, self.targets[idx]


def preload_grayscale_subset(
    base_dataset: ImageFolder,
    indices: Sequence[int],
) -> tuple[list[np.ndarray], list[int]]:
    """Decode and cache a subset of ``ImageFolder`` samples as uint8 grayscale arrays."""
    images: list[np.ndarray] = []
    targets: list[int] = []
    for sample_idx in indices:
        path, target = base_dataset.samples[int(sample_idx)]
        with Image.open(path) as img:
            images.append(np.asarray(img.convert("L"), dtype=np.uint8).copy())
        targets.append(int(target))
    return images, targets


def _count_images(directory: Path) -> int:
    return sum(
        1 for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def validate_dataset_dir(data_dir: Path | str) -> tuple[Path, Path]:
    """Validate FER2013 directory structure containing ``train/`` and ``test/`` class folders.

    Raises:
        FileNotFoundError: If required directories are missing.
        ValueError: If class folders mismatch or contain no image files.
    """
    root = Path(data_dir)
    train_dir = root / "train"
    test_dir = root / "test"

    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError(
            f"FER2013 dataset not found under '{root}'. "
            "Place the DLE FER2013 'train/' and 'test/' folders directly inside "
            f"'{root}' (e.g. '{train_dir}/angry/*.png' and '{test_dir}/angry/*.png')."
        )

    train_classes = sorted(d.name for d in train_dir.iterdir() if d.is_dir())
    test_classes = sorted(d.name for d in test_dir.iterdir() if d.is_dir())

    if not train_classes:
        raise ValueError(f"No class subdirectories found inside '{train_dir}'.")
    if train_classes != test_classes:
        raise ValueError(
            f"Class subdirectories mismatch between train ({train_classes}) "
            f"and test ({test_classes})."
        )

    for split_dir, split_name in ((train_dir, "train"), (test_dir, "test")):
        empty = [c for c in train_classes if _count_images(split_dir / c) == 0]
        if empty:
            raise ValueError(f"Empty class folder(s) in {split_name} split: {empty}.")

    return train_dir, test_dir


def _validate_split_indices(
    train_idx: list[int],
    val_idx: list[int],
    num_samples: int,
) -> None:
    if len(train_idx) + len(val_idx) != num_samples:
        raise ValueError(
            f"Split indices cover {len(train_idx) + len(val_idx)} samples, expected {num_samples}."
        )
    train_set = set(train_idx)
    val_set = set(val_idx)
    if len(train_set) != len(train_idx) or len(val_set) != len(val_idx):
        raise ValueError("Split file contains duplicate sample indices.")
    if train_set.intersection(val_set):
        raise ValueError("Split file contains overlapping train and validation indices.")
    combined = train_set | val_set
    if min(combined) < 0 or max(combined) >= num_samples:
        raise ValueError("Split file contains out-of-range sample indices.")


def create_or_load_splits(
    targets: Sequence[int],
    val_ratio: float = 0.15,
    seed: int = 42,
    split_file: Path | str | None = None,
    overwrite: bool = False,
) -> tuple[list[int], list[int]]:
    """Create or reload a deterministic stratified train/validation split.

    Ensures every ablation experiment uses the exact same validation partition.
    Raises ``ValueError`` if an existing ``split_file`` has mismatched metadata
    unless ``overwrite=True`` is explicitly requested.
    """
    if not (0.0 < val_ratio < 0.5):
        raise ValueError("val_ratio must be in (0.0, 0.5).")

    targets_arr = np.asarray(targets, dtype=np.int64)
    num_samples = int(targets_arr.shape[0])
    split_path = Path(split_file) if split_file is not None else None

    if split_path is not None and split_path.is_file() and not overwrite:
        with split_path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        saved_seed = payload.get("seed")
        saved_ratio = payload.get("val_ratio")
        saved_count = payload.get("num_samples")
        if (
            saved_seed is None
            or saved_ratio is None
            or saved_count is None
            or int(saved_seed) != int(seed)
            or not np.isclose(float(saved_ratio), float(val_ratio), atol=1e-9)
            or int(saved_count) != num_samples
        ):
            raise ValueError(
                f"Existing split file '{split_path}' does not match requested "
                f"(seed={seed}, val_ratio={val_ratio}, num_samples={num_samples}). "
                "Delete it or pass overwrite=True."
            )
        train_idx = [int(i) for i in payload["train_indices"]]
        val_idx = [int(i) for i in payload["val_indices"]]
        _validate_split_indices(train_idx, val_idx, num_samples)
        return train_idx, val_idx

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    train_idx_arr, val_idx_arr = next(splitter.split(np.zeros(num_samples), targets_arr))
    train_idx = [int(i) for i in sorted(train_idx_arr.tolist())]
    val_idx = [int(i) for i in sorted(val_idx_arr.tolist())]

    if split_path is not None:
        split_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=split_path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "seed": int(seed),
                        "val_ratio": float(val_ratio),
                        "num_samples": num_samples,
                        "train_indices": train_idx,
                        "val_indices": val_idx,
                    },
                    fh,
                )
            os.replace(tmp_name, split_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    return train_idx, val_idx


def compute_class_weights(
    targets: Sequence[int],
    num_classes: int,
    mode: ClassWeightMode = "none",
) -> torch.Tensor | None:
    """Compute class weights for ``CrossEntropyLoss``.

    Args:
        targets: Class integer labels from the training split only.
        num_classes: Total number of classes.
        mode: ``"none"``, ``"balanced"``, or ``"sqrt_balanced"``.

    Returns:
        1D float32 weight tensor of length ``num_classes``, or ``None`` if ``mode == "none"``.
    """
    if mode == "none":
        return None
    if mode not in ("balanced", "sqrt_balanced"):
        raise ValueError(
            f"Unsupported class_weight_mode '{mode}'. Use 'none', 'balanced', or 'sqrt_balanced'."
        )

    targets_arr = np.asarray(targets, dtype=np.int64)
    if targets_arr.size == 0:
        raise ValueError("Cannot compute class weights from empty targets.")
    if int(targets_arr.min()) < 0 or int(targets_arr.max()) >= num_classes:
        raise ValueError(
            f"Target labels must lie in [0, {num_classes - 1}], "
            f"got [{int(targets_arr.min())}, {int(targets_arr.max())}]."
        )

    counts = np.bincount(targets_arr, minlength=num_classes).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError(f"Cannot compute class weights: missing classes in counts {counts}.")

    total = float(counts.sum())
    weights = total / (num_classes * counts)
    if mode == "sqrt_balanced":
        weights = np.sqrt(weights)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def build_dataloaders(
    data_dir: Path | str,
    batch_size: int = 64,
    img_size: int = 48,
    augment: bool = False,
    strong_augment: bool = False,
    val_ratio: float = 0.15,
    seed: int = 42,
    num_workers: int = 0,
    split_file: Path | str | None = None,
    pin_memory: bool = False,
    preload: bool = True,
) -> DataBundle:
    """Build train, validation, and held-out test dataloaders from FER2013 folders."""
    train_dir, test_dir = validate_dataset_dir(data_dir)

    base_train = ImageFolder(root=str(train_dir))
    test_dataset = ImageFolder(root=str(test_dir), transform=get_eval_transform(img_size))

    if base_train.classes != test_dataset.classes:
        raise ValueError(
            f"ImageFolder class mapping mismatch: train={base_train.classes}, "
            f"test={test_dataset.classes}."
        )

    train_idx, val_idx = create_or_load_splits(
        targets=base_train.targets,
        val_ratio=val_ratio,
        seed=seed,
        split_file=split_file,
    )

    train_transform = get_train_transform(
        img_size=img_size,
        augment=augment,
        strong_augment=strong_augment,
    )
    eval_transform = get_eval_transform(img_size=img_size)

    if preload:
        train_imgs, train_targets = preload_grayscale_subset(base_train, train_idx)
        val_imgs, val_targets = preload_grayscale_subset(base_train, val_idx)
        train_dataset: Dataset[tuple[torch.Tensor, int]] = InMemorySubset(
            images=train_imgs,
            targets=train_targets,
            transform=train_transform,
        )
        val_dataset: Dataset[tuple[torch.Tensor, int]] = InMemorySubset(
            images=val_imgs,
            targets=val_targets,
            transform=eval_transform,
        )
    else:
        train_dataset = SubsetWithTransform(
            base_dataset=base_train,
            indices=train_idx,
            transform=train_transform,
        )
        val_dataset = SubsetWithTransform(
            base_dataset=base_train,
            indices=val_idx,
            transform=eval_transform,
        )
        train_targets = [int(base_train.targets[i]) for i in train_idx]
        val_targets = [int(base_train.targets[i]) for i in val_idx]

    test_targets = [int(t) for t in test_dataset.targets]

    generator = torch.Generator()
    generator.manual_seed(seed)

    # Avoid a trailing batch of size 1 during training, which breaks BatchNorm layers.
    drop_last = (
        batch_size > 1
        and len(train_dataset) > batch_size
        and (len(train_dataset) % batch_size == 1)
    )
    persistent = num_workers > 0 and sys.platform != "win32"

    train_loader: DataLoader[tuple[torch.Tensor, int]] = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
        drop_last=drop_last,
        generator=generator,
    )
    val_loader: DataLoader[tuple[torch.Tensor, int]] = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=False,
    )
    test_loader: DataLoader[tuple[torch.Tensor, int]] = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=False,
    )

    return DataBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        class_names=list(base_train.classes),
        train_targets=train_targets,
        val_targets=val_targets,
        test_targets=test_targets,
    )


def build_test_loader(
    data_dir: Path | str,
    batch_size: int = 64,
    img_size: int = 48,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> tuple[DataLoader[tuple[torch.Tensor, int]], list[str]]:
    """Build only the held-out test DataLoader without touching ``train/`` or ``splits.json``."""
    test_dir = Path(data_dir) / "test"
    if not test_dir.is_dir():
        raise FileNotFoundError(
            f"Test folder not found at '{test_dir}'. Place FER2013 'test/' under '{data_dir}'."
        )
    test_dataset = ImageFolder(root=str(test_dir), transform=get_eval_transform(img_size))
    if not test_dataset.classes:
        raise ValueError(f"No class subdirectories found inside '{test_dir}'.")
    loader: DataLoader[tuple[torch.Tensor, int]] = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=False,
    )
    return loader, list(test_dataset.classes)


def get_class_distribution(
    data_dir: Path | str,
    val_ratio: float = 0.15,
    seed: int = 42,
    split_file: Path | str | None = None,
) -> pd.DataFrame:
    """Compute per-class counts and percentages across train_sub, val_sub, and test splits."""
    train_dir, test_dir = validate_dataset_dir(data_dir)
    base_train = ImageFolder(root=str(train_dir))
    base_test = ImageFolder(root=str(test_dir))
    class_names = list(base_train.classes)
    num_classes = len(class_names)

    train_idx, val_idx = create_or_load_splits(
        targets=base_train.targets,
        val_ratio=val_ratio,
        seed=seed,
        split_file=split_file,
    )

    train_sub_targets = np.asarray([base_train.targets[i] for i in train_idx], dtype=np.int64)
    val_sub_targets = np.asarray([base_train.targets[i] for i in val_idx], dtype=np.int64)
    train_total_targets = np.asarray(base_train.targets, dtype=np.int64)
    test_targets = np.asarray(base_test.targets, dtype=np.int64)

    train_sub_counts = np.bincount(train_sub_targets, minlength=num_classes)
    val_sub_counts = np.bincount(val_sub_targets, minlength=num_classes)
    train_total_counts = np.bincount(train_total_targets, minlength=num_classes)
    test_counts = np.bincount(test_targets, minlength=num_classes)

    rows = []
    for idx, cls_name in enumerate(class_names):
        rows.append(
            {
                "class": cls_name,
                "train_sub": int(train_sub_counts[idx]),
                "val_sub": int(val_sub_counts[idx]),
                "train_total": int(train_total_counts[idx]),
                "train_pct": round(100.0 * float(train_total_counts[idx]) / len(base_train), 2),
                "test": int(test_counts[idx]),
                "test_pct": round(100.0 * float(test_counts[idx]) / len(base_test), 2),
            }
        )
    return pd.DataFrame(rows)
