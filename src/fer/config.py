"""Typed configuration dataclasses and controlled ablation experiment definitions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal

FER_CLASSES: tuple[str, ...] = (
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
)

ArchType = Literal["baseline", "deep", "resnet"]
OptimizerType = Literal["adam", "adamw", "sgd"]
SchedulerType = Literal["none", "cosine", "plateau"]
ClassWeightMode = Literal["none", "balanced", "sqrt_balanced"]


@dataclass(frozen=True)
class ModelConfig:
    """Architecture configuration for FER2013 CNN models."""

    arch: ArchType = "baseline"
    channels: tuple[int, ...] = (32, 64, 128)
    use_batchnorm: bool = False
    dropout: float = 0.0
    fc_hidden: int = 256
    num_classes: int = 7
    img_size: int = 48

    def __post_init__(self) -> None:
        if self.arch not in ("baseline", "deep", "resnet"):
            raise ValueError(f"Unsupported architecture '{self.arch}'.")
        if not self.channels or any(c <= 0 for c in self.channels):
            raise ValueError("channels must be a non-empty tuple of positive integers.")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError("dropout must be in [0.0, 1.0).")
        if self.fc_hidden < 1:
            raise ValueError("fc_hidden must be >= 1.")
        if self.num_classes < 2:
            raise ValueError("num_classes must be >= 2.")
        if self.img_size < 16:
            raise ValueError("img_size must be >= 16.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to pure JSON/Python primitives safe for weights_only checkpoints."""
        return {
            "arch": self.arch,
            "channels": [int(c) for c in self.channels],
            "use_batchnorm": bool(self.use_batchnorm),
            "dropout": float(self.dropout),
            "fc_hidden": int(self.fc_hidden),
            "num_classes": int(self.num_classes),
            "img_size": int(self.img_size),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelConfig:
        """Reconstruct a ``ModelConfig`` from a serialized dictionary."""
        return cls(
            arch=data["arch"],
            channels=tuple(int(c) for c in data["channels"]),
            use_batchnorm=bool(data["use_batchnorm"]),
            dropout=float(data["dropout"]),
            fc_hidden=int(data["fc_hidden"]),
            num_classes=int(data["num_classes"]),
            img_size=int(data["img_size"]),
        )


@dataclass(frozen=True)
class ExperimentConfig:
    """Full reproducible configuration for a single training experiment."""

    name: str
    description: str
    model: ModelConfig
    epochs: int = 35
    batch_size: int = 64
    learning_rate: float = 1e-3
    optimizer: OptimizerType = "adam"
    weight_decay: float = 0.0
    scheduler: SchedulerType = "none"
    use_augmentation: bool = False
    strong_augmentation: bool = False
    class_weight_mode: ClassWeightMode = "none"
    label_smoothing: float = 0.0
    seed: int = 42

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1.")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be > 0.")
        if self.optimizer not in ("adam", "adamw", "sgd"):
            raise ValueError(f"Unsupported optimizer '{self.optimizer}'.")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay must be >= 0.0.")
        if self.scheduler not in ("none", "cosine", "plateau"):
            raise ValueError(f"Unsupported scheduler '{self.scheduler}'.")
        if self.class_weight_mode not in ("none", "balanced", "sqrt_balanced"):
            raise ValueError(f"Unsupported class_weight_mode '{self.class_weight_mode}'.")
        if not (0.0 <= self.label_smoothing < 1.0):
            raise ValueError("label_smoothing must be in [0.0, 1.0).")

    def with_overrides(
        self,
        *,
        epochs: int | None = None,
        batch_size: int | None = None,
        seed: int | None = None,
    ) -> ExperimentConfig:
        """Return a new config with optional CLI overrides applied."""
        updates: dict[str, Any] = {}
        if epochs is not None:
            updates["epochs"] = epochs
        if batch_size is not None:
            updates["batch_size"] = batch_size
        if seed is not None:
            updates["seed"] = seed
        return replace(self, **updates) if updates else self

    def to_dict(self) -> dict[str, Any]:
        """Serialize to pure JSON/Python primitives."""
        return {
            "name": self.name,
            "description": self.description,
            "model": self.model.to_dict(),
            "epochs": int(self.epochs),
            "batch_size": int(self.batch_size),
            "learning_rate": float(self.learning_rate),
            "optimizer": self.optimizer,
            "weight_decay": float(self.weight_decay),
            "scheduler": self.scheduler,
            "use_augmentation": bool(self.use_augmentation),
            "strong_augmentation": bool(self.strong_augmentation),
            "class_weight_mode": self.class_weight_mode,
            "label_smoothing": float(self.label_smoothing),
            "seed": int(self.seed),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExperimentConfig:
        """Reconstruct an ``ExperimentConfig`` from a serialized dictionary."""
        return cls(
            name=str(data["name"]),
            description=str(data["description"]),
            model=ModelConfig.from_dict(data["model"]),
            epochs=int(data["epochs"]),
            batch_size=int(data["batch_size"]),
            learning_rate=float(data["learning_rate"]),
            optimizer=data["optimizer"],
            weight_decay=float(data["weight_decay"]),
            scheduler=data["scheduler"],
            use_augmentation=bool(data["use_augmentation"]),
            strong_augmentation=bool(data.get("strong_augmentation", False)),
            class_weight_mode=data["class_weight_mode"],
            label_smoothing=float(data["label_smoothing"]),
            seed=int(data["seed"]),
        )


def _baseline_model() -> ModelConfig:
    return ModelConfig(
        arch="baseline",
        channels=(32, 64, 128),
        use_batchnorm=False,
        dropout=0.0,
        fc_hidden=256,
        num_classes=7,
        img_size=48,
    )


ABLATION_EXPERIMENTS: dict[str, ExperimentConfig] = {
    "baseline": ExperimentConfig(
        name="baseline",
        description="Baseline 3-block CNN (no BN, no dropout, no augmentation, Adam 1e-3)",
        model=_baseline_model(),
        epochs=35,
        batch_size=64,
        learning_rate=1e-3,
        optimizer="adam",
        weight_decay=0.0,
        scheduler="none",
        use_augmentation=False,
        class_weight_mode="none",
        label_smoothing=0.0,
        seed=42,
    ),
    "exp1_deeper_cnn": ExperimentConfig(
        name="exp1_deeper_cnn",
        description=(
            "Strategy 1: Deeper 4-block double-conv CNN (32-64-128-256) with AdaptiveAvgPool"
        ),
        model=ModelConfig(
            arch="deep",
            channels=(32, 64, 128, 256),
            use_batchnorm=False,
            dropout=0.0,
            fc_hidden=256,
            num_classes=7,
            img_size=48,
        ),
        epochs=35,
        batch_size=64,
        learning_rate=1e-3,
        optimizer="adam",
        weight_decay=0.0,
        scheduler="none",
        use_augmentation=False,
        class_weight_mode="none",
        label_smoothing=0.0,
        seed=42,
    ),
    "exp2_regularization": ExperimentConfig(
        name="exp2_regularization",
        description="Strategy 2: Baseline + BatchNorm + Dropout(0.5) + AdamW weight decay(1e-4)",
        model=ModelConfig(
            arch="baseline",
            channels=(32, 64, 128),
            use_batchnorm=True,
            dropout=0.5,
            fc_hidden=256,
            num_classes=7,
            img_size=48,
        ),
        epochs=35,
        batch_size=64,
        learning_rate=1e-3,
        optimizer="adamw",
        weight_decay=1e-4,
        scheduler="none",
        use_augmentation=False,
        class_weight_mode="none",
        label_smoothing=0.0,
        seed=42,
    ),
    "exp3_augmentation": ExperimentConfig(
        name="exp3_augmentation",
        description=(
            "Strategy 3: Baseline + train-only data augmentation (flip, rotate, affine, erase)"
        ),
        model=_baseline_model(),
        epochs=35,
        batch_size=64,
        learning_rate=1e-3,
        optimizer="adam",
        weight_decay=0.0,
        scheduler="none",
        use_augmentation=True,
        class_weight_mode="none",
        label_smoothing=0.0,
        seed=42,
    ),
    "exp4_class_imbalance": ExperimentConfig(
        name="exp4_class_imbalance",
        description="Strategy 4: Baseline + sqrt-balanced class weights in CrossEntropyLoss",
        model=_baseline_model(),
        epochs=35,
        batch_size=64,
        learning_rate=1e-3,
        optimizer="adam",
        weight_decay=0.0,
        scheduler="none",
        use_augmentation=False,
        class_weight_mode="sqrt_balanced",
        label_smoothing=0.0,
        seed=42,
    ),
    "exp5_lr_scheduler": ExperimentConfig(
        name="exp5_lr_scheduler",
        description="Strategy 5: Baseline + AdamW(1e-4) + CosineAnnealingLR scheduler",
        model=_baseline_model(),
        epochs=35,
        batch_size=64,
        learning_rate=1e-3,
        optimizer="adamw",
        weight_decay=1e-4,
        scheduler="cosine",
        use_augmentation=False,
        class_weight_mode="none",
        label_smoothing=0.0,
        seed=42,
    ),
    "exp6_combined": ExperimentConfig(
        name="exp6_combined",
        description=(
            "Combined candidate: 4-block DeepFERCNN (64-128-256-512) + BN + Dropout(0.4) + "
            "Augmentation + sqrt-balanced weights + AdamW + CosineLR + LabelSmoothing(0.05)"
        ),
        model=ModelConfig(
            arch="deep",
            channels=(64, 128, 256, 512),
            use_batchnorm=True,
            dropout=0.4,
            fc_hidden=512,
            num_classes=7,
            img_size=48,
        ),
        epochs=35,
        batch_size=64,
        learning_rate=1e-3,
        optimizer="adamw",
        weight_decay=1e-4,
        scheduler="cosine",
        use_augmentation=True,
        class_weight_mode="sqrt_balanced",
        label_smoothing=0.05,
        seed=42,
    ),
    "exp7_resnet_fer": ExperimentConfig(
        name="exp7_resnet_fer",
        description=(
            "Upgrade: 4-stage ResFERNet (64-128-256-512) + RandomResizedCrop/ColorJitter/"
            "Flip/Rotate/Erasing + sqrt-balanced weights + SGD Nesterov + CosineLR + "
            "LabelSmoothing(0.05)"
        ),
        model=ModelConfig(
            arch="resnet",
            channels=(64, 128, 256, 512),
            use_batchnorm=True,
            dropout=0.35,
            fc_hidden=512,
            num_classes=7,
            img_size=48,
        ),
        epochs=75,
        batch_size=64,
        learning_rate=0.05,
        optimizer="sgd",
        weight_decay=5e-4,
        scheduler="cosine",
        use_augmentation=True,
        strong_augmentation=True,
        class_weight_mode="sqrt_balanced",
        label_smoothing=0.05,
        seed=42,
    ),
}
