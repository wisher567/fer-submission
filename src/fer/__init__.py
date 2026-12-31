"""Facial Expression Recognition (FER2013) package."""

from fer.config import (
    ABLATION_EXPERIMENTS,
    FER_CLASSES,
    ExperimentConfig,
    ModelConfig,
)
from fer.models import BaselineCNN, DeepFERCNN, build_model, count_parameters
from fer.seed import get_device, set_seed

__version__ = "0.1.0"

__all__ = [
    "ABLATION_EXPERIMENTS",
    "BaselineCNN",
    "DeepFERCNN",
    "ExperimentConfig",
    "FER_CLASSES",
    "ModelConfig",
    "__version__",
    "build_model",
    "count_parameters",
    "get_device",
    "set_seed",
]
