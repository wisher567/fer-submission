"""Shared pytest fixtures creating a synthetic FER2013 dataset directory."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fer.config import FER_CLASSES


def _write_synthetic_split(root: Path, counts_per_class: dict[str, int], seed: int) -> None:
    rng = np.random.default_rng(seed)
    for cls_idx, cls_name in enumerate(FER_CLASSES):
        cls_dir = root / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        n_imgs = counts_per_class[cls_name]
        base_level = min(220, 25 + cls_idx * 30)
        for img_idx in range(n_imgs):
            noise = rng.integers(-20, 21, size=(48, 48), dtype=np.int16)
            arr = np.clip(base_level + noise, 0, 255).astype(np.uint8)
            Image.fromarray(arr, mode="L").save(cls_dir / f"{cls_name}_{img_idx:03d}.png")


@pytest.fixture()
def synthetic_fer_dir(tmp_path: Path) -> Path:
    """Create a small imbalanced FER2013 train/test tree with 48x48 grayscale PNGs."""
    data_dir = tmp_path / "fer2013"
    train_counts = {
        "angry": 8,
        "disgust": 4,
        "fear": 8,
        "happy": 12,
        "neutral": 8,
        "sad": 8,
        "surprise": 8,
    }
    test_counts = {cls_name: 4 for cls_name in FER_CLASSES}
    _write_synthetic_split(data_dir / "train", train_counts, seed=101)
    _write_synthetic_split(data_dir / "test", test_counts, seed=202)
    return data_dir
