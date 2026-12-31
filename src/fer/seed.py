"""Reproducibility and device selection utilities."""

from __future__ import annotations

import random

import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def get_device(preferred: str = "auto") -> torch.device:
    """Resolve a PyTorch compute device.

    Args:
        preferred: One of ``"auto"``, ``"cuda"``, or ``"cpu"``.

    Returns:
        Selected ``torch.device``.

    Raises:
        ValueError: If ``preferred`` is unknown.
        RuntimeError: If ``"cuda"`` is requested but unavailable.
    """
    choice = preferred.lower().strip()
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    if choice == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device option '{preferred}'. Use 'auto', 'cuda', or 'cpu'.")
