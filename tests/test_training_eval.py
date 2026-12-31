"""Integration tests for training loop, checkpointing, metrics, and ablation suite."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from fer.config import ABLATION_EXPERIMENTS, FER_CLASSES
from fer.metrics import compute_classification_metrics, format_metrics_table
from fer.trainer import (
    load_checkpoint,
    merge_and_select_best,
    run_ablation_suite,
    run_experiment,
    sanitize_experiment_name,
)


def test_compute_classification_metrics_and_table() -> None:
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 2]
    metrics = compute_classification_metrics(y_true, y_pred, ["angry", "happy", "sad"])

    assert pytest.approx(metrics["accuracy"], rel=1e-5) == 5 / 6
    assert metrics["num_samples"] == 6
    assert len(metrics["confusion_matrix"]) == 3
    table = format_metrics_table(metrics)
    assert "Accuracy:" in table
    assert "angry" in table


def test_run_experiment_and_weights_only_load(synthetic_fer_dir: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "out_single"
    cfg = ABLATION_EXPERIMENTS["baseline"].with_overrides(epochs=2, batch_size=8)
    summary = run_experiment(
        exp_config=cfg,
        data_dir=synthetic_fer_dir,
        output_dir=out_dir,
        device=torch.device("cpu"),
        val_ratio=0.25,
        num_workers=0,
    )

    ckpt_path = Path(summary["checkpoint"])
    assert ckpt_path.is_file()
    assert (out_dir / "history" / "baseline.json").is_file()
    assert (out_dir / "metrics" / "baseline_val_metrics.json").is_file()
    assert (out_dir / "plots" / "baseline_curves.png").is_file()
    assert (out_dir / "plots" / "baseline_val_confusion_matrix.png").is_file()

    model, payload = load_checkpoint(ckpt_path, device=torch.device("cpu"))
    assert payload["class_names"] == sorted(FER_CLASSES)
    assert payload["experiment_name"] == "baseline"
    with torch.no_grad():
        logits = model(torch.randn(2, 1, 48, 48))
    assert logits.shape == (2, 7)


def test_run_ablation_suite_generates_comparison_artifacts(
    synthetic_fer_dir: Path, tmp_path: Path
) -> None:
    out_dir = tmp_path / "out_suite"
    results_df = run_ablation_suite(
        experiment_names=["baseline", "exp2_regularization"],
        data_dir=synthetic_fer_dir,
        output_dir=out_dir,
        device=torch.device("cpu"),
        epochs_override=2,
        batch_size_override=8,
        val_ratio=0.25,
        num_workers=0,
    )

    assert len(results_df) == 2
    assert "delta_vs_baseline_pct" in results_df.columns
    assert (out_dir / "ablation_results.csv").is_file()
    assert (out_dir / "ablation_results.md").is_file()
    assert (out_dir / "checkpoints" / "best_model.pt").is_file()
    assert (out_dir / "best_model_info.json").is_file()
    assert (out_dir / "plots" / "ablation_comparison.png").is_file()
    assert (out_dir / "plots" / "ablation_val_curves.png").is_file()

    with (out_dir / "best_model_info.json").open("r", encoding="utf-8") as fh:
        info = json.load(fh)
    assert info["selected_experiment"] in ("baseline", "exp2_regularization")


def test_ablation_and_checkpoint_validation(synthetic_fer_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Invalid experiment name"):
        sanitize_experiment_name("../escape")

    with pytest.raises(ValueError, match="non-empty"):
        run_ablation_suite(
            experiment_names=[],
            data_dir=synthetic_fer_dir,
            output_dir=tmp_path / "empty",
            device=torch.device("cpu"),
        )

    with pytest.raises(ValueError, match="Duplicate"):
        run_ablation_suite(
            experiment_names=["baseline", "baseline"],
            data_dir=synthetic_fer_dir,
            output_dir=tmp_path / "dup",
            device=torch.device("cpu"),
        )

    bad_ckpt = tmp_path / "bad.pt"
    torch.save({"foo": "bar"}, bad_ckpt)
    with pytest.raises(ValueError, match="missing required keys"):
        load_checkpoint(bad_ckpt, device=torch.device("cpu"))


def test_merge_and_select_best_promotes_winner(synthetic_fer_dir: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "merge_out"
    base_cfg = ABLATION_EXPERIMENTS["baseline"].with_overrides(epochs=1, batch_size=8)
    summary = run_experiment(
        exp_config=base_cfg,
        data_dir=synthetic_fer_dir,
        output_dir=out_dir,
        device=torch.device("cpu"),
        val_ratio=0.25,
        num_workers=0,
    )
    assert merge_and_select_best(summary, out_dir) is True
    assert (out_dir / "ablation_results.csv").is_file()
    assert (out_dir / "checkpoints" / "best_model.pt").is_file()
    assert (out_dir / "best_model_info.json").is_file()
