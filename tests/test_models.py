"""Tests for CNN architectures, config serialization, and forward pass shapes."""

from __future__ import annotations

import pytest
import torch

from fer.config import ABLATION_EXPERIMENTS, ExperimentConfig, ModelConfig
from fer.models import BaselineCNN, DeepFERCNN, ResFERNet, build_model, count_parameters
from fer.seed import get_device, set_seed


@pytest.mark.parametrize("exp_name", list(ABLATION_EXPERIMENTS.keys()))
def test_all_ablation_models_forward_shape(exp_name: str) -> None:
    cfg = ABLATION_EXPERIMENTS[exp_name]
    model = build_model(cfg.model)
    model.eval()

    x = torch.randn(4, 1, cfg.model.img_size, cfg.model.img_size)
    with torch.no_grad():
        out = model(x)

    assert out.shape == (4, cfg.model.num_classes)
    assert torch.isfinite(out).all()
    assert count_parameters(model) > 0


def test_baseline_and_deep_eval_determinism() -> None:
    set_seed(123)
    x = torch.randn(2, 1, 48, 48)

    for cfg in (
        ABLATION_EXPERIMENTS["baseline"].model,
        ABLATION_EXPERIMENTS["exp6_combined"].model,
    ):
        model = build_model(cfg)
        model.eval()
        with torch.no_grad():
            y1 = model(x)
            y2 = model(x)
        assert torch.allclose(y1, y2)


def test_baseline_divisibility_validation() -> None:
    cfg = ModelConfig(arch="baseline", channels=(16, 32, 64), img_size=50)
    with pytest.raises(ValueError, match="divisible"):
        BaselineCNN(cfg)


def test_deep_cnn_instance_type() -> None:
    model = build_model(ABLATION_EXPERIMENTS["exp1_deeper_cnn"].model)
    assert isinstance(model, DeepFERCNN)


def test_resnet_fer_instance_type_and_validation() -> None:
    model = build_model(ABLATION_EXPERIMENTS["exp7_resnet_fer"].model)
    assert isinstance(model, ResFERNet)
    bad_cfg = ModelConfig(arch="resnet", channels=(32,), img_size=48)
    with pytest.raises(ValueError, match="at least 2"):
        ResFERNet(bad_cfg)


def test_config_roundtrip_serialization() -> None:
    cfg = ABLATION_EXPERIMENTS["exp6_combined"]
    restored = ExperimentConfig.from_dict(cfg.to_dict())
    assert restored == cfg


def test_get_device_cpu_and_invalid() -> None:
    assert get_device("cpu").type == "cpu"
    assert get_device("auto").type in ("cuda", "cpu")
    with pytest.raises(ValueError, match="Unsupported device"):
        get_device("tpu")
