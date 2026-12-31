"""CNN model architectures for FER2013 facial expression classification."""

from __future__ import annotations

import torch
from torch import nn

from fer.config import ModelConfig


def _init_weights(module: nn.Module) -> None:
    """Apply Kaiming initialization for Conv/Linear layers and unit init for BatchNorm."""
    if isinstance(module, nn.Conv2d):
        nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Linear):
        nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


def _init_classification_head(layer: nn.Linear) -> None:
    """Use Xavier init for the final logit projection (no following ReLU)."""
    nn.init.xavier_uniform_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


class BaselineCNN(nn.Module):
    """Compact 3-block CNN baseline (Conv -> [BN] -> ReLU -> MaxPool) with MLP head."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        min_spatial = 2 ** len(config.channels)
        if config.img_size < min_spatial:
            raise ValueError(
                f"img_size ({config.img_size}) must be >= {min_spatial} "
                f"for {len(config.channels)} pooling blocks."
            )
        num_blocks = len(config.channels)
        downsample = 2**num_blocks
        if config.img_size % downsample != 0:
            raise ValueError(
                f"img_size ({config.img_size}) must be divisible by {downsample} "
                f"for {num_blocks} pooling blocks."
            )

        blocks: list[nn.Module] = []
        in_ch = 1
        for out_ch in config.channels:
            layers: list[nn.Module] = [
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=not config.use_batchnorm),
            ]
            if config.use_batchnorm:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU())
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            blocks.append(nn.Sequential(*layers))
            in_ch = out_ch

        self.features = nn.Sequential(*blocks)

        spatial_out = config.img_size // downsample
        flat_dim = config.channels[-1] * spatial_out * spatial_out

        head: list[nn.Module] = [nn.Flatten()]
        if config.dropout > 0.0:
            head.append(nn.Dropout(p=config.dropout))
        head.append(nn.Linear(flat_dim, config.fc_hidden))
        head.append(nn.ReLU())
        if config.dropout > 0.0:
            head.append(nn.Dropout(p=config.dropout))
        final_head = nn.Linear(config.fc_hidden, config.num_classes)
        head.append(final_head)
        self.classifier = nn.Sequential(*head)

        self.apply(_init_weights)
        _init_classification_head(final_head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, H, W) e.g. (B, 1, 48, 48)
        x = self.features(x)  # -> (B, C_last, H/2^k, W/2^k) e.g. (B, 128, 6, 6)
        logits = self.classifier(x)  # -> (B, num_classes)
        return logits


class DeepFERCNN(nn.Module):
    """Deeper 4-block double-conv CNN with adaptive pooling for FER2013."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        min_spatial = 2 ** len(config.channels)
        if config.img_size < min_spatial:
            raise ValueError(
                f"img_size ({config.img_size}) must be >= {min_spatial} "
                f"for {len(config.channels)} pooling blocks."
            )

        blocks: list[nn.Module] = []
        in_ch = 1
        for out_ch in config.channels:
            layers: list[nn.Module] = [
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=not config.use_batchnorm),
            ]
            if config.use_batchnorm:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU())
            layers.append(
                nn.Conv2d(
                    out_ch,
                    out_ch,
                    kernel_size=3,
                    padding=1,
                    bias=not config.use_batchnorm,
                )
            )
            if config.use_batchnorm:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU())
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            if config.dropout > 0.0:
                layers.append(nn.Dropout2d(p=0.15))
            blocks.append(nn.Sequential(*layers))
            in_ch = out_ch

        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d((2, 2))

        flat_dim = config.channels[-1] * 2 * 2
        head: list[nn.Module] = [nn.Flatten()]
        if config.dropout > 0.0:
            head.append(nn.Dropout(p=config.dropout))
        head.append(nn.Linear(flat_dim, config.fc_hidden, bias=not config.use_batchnorm))
        if config.use_batchnorm:
            head.append(nn.BatchNorm1d(config.fc_hidden))
        head.append(nn.ReLU())
        if config.dropout > 0.0:
            head.append(nn.Dropout(p=config.dropout))
        final_head = nn.Linear(config.fc_hidden, config.num_classes)
        head.append(final_head)
        self.classifier = nn.Sequential(*head)

        self.apply(_init_weights)
        _init_classification_head(final_head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, H, W) e.g. (B, 1, 48, 48)
        x = self.features(x)  # -> (B, C_last, H/2^k, W/2^k) e.g. (B, 256, 3, 3)
        x = self.pool(x)  # -> (B, C_last, 2, 2)
        logits = self.classifier(x)  # -> (B, num_classes)
        return logits


class ResidualBlock(nn.Module):
    """Standard 3x3 residual block with BatchNorm and optional projection shortcut."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        if stride != 1 or in_ch != out_ch:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = out + identity
        return self.relu(out)


class ResFERNet(nn.Module):
    """48x48-friendly ResNet-style CNN with 3x3 stride-1 stem for FER2013."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        if len(config.channels) < 2:
            raise ValueError("ResFERNet requires at least 2 stage channel widths.")
        min_spatial = 2 ** (len(config.channels) - 1)
        if config.img_size < min_spatial:
            raise ValueError(
                f"img_size ({config.img_size}) must be >= {min_spatial} "
                f"for {len(config.channels)} residual stages."
            )

        c0 = config.channels[0]
        self.stem = nn.Sequential(
            nn.Conv2d(1, c0, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c0),
            nn.ReLU(),
        )

        stages: list[nn.Module] = []
        in_ch = c0
        for stage_idx, out_ch in enumerate(config.channels):
            stride = 1 if stage_idx == 0 else 2
            stages.append(
                nn.Sequential(
                    ResidualBlock(in_ch, out_ch, stride=stride),
                    ResidualBlock(out_ch, out_ch, stride=1),
                )
            )
            in_ch = out_ch
        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.drop = nn.Dropout(p=config.dropout) if config.dropout > 0.0 else nn.Identity()
        self.fc = nn.Linear(config.channels[-1], config.num_classes)

        self.apply(_init_weights)
        _init_classification_head(self.fc)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, 48, 48)
        x = self.stem(x)  # -> (B, c0, 48, 48)
        x = self.stages(x)  # -> (B, c_last, 6, 6) for 4 stages
        x = self.pool(x)  # -> (B, c_last, 1, 1)
        x = torch.flatten(x, 1)  # -> (B, c_last)
        x = self.drop(x)
        return self.fc(x)  # -> (B, num_classes)


def build_model(config: ModelConfig) -> nn.Module:
    """Instantiate a CNN architecture matching ``config.arch``."""
    if config.arch == "baseline":
        return BaselineCNN(config)
    if config.arch == "deep":
        return DeepFERCNN(config)
    if config.arch == "resnet":
        return ResFERNet(config)
    raise ValueError(f"Unsupported architecture '{config.arch}'.")


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters in a PyTorch module."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
