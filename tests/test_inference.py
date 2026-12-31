"""Tests for preprocessing parity, predictor, EMA smoother, and frame annotation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from fer.config import ABLATION_EXPERIMENTS, FER_CLASSES
from fer.inference import (
    ExpressionPrediction,
    FaceDetector,
    FacialExpressionPredictor,
    ProbabilitySmoother,
    annotate_frame,
)
from fer.models import build_model
from fer.trainer import save_checkpoint
from fer.transforms import (
    auto_expose_gray,
    extract_face_gray,
    get_eval_transform,
    preprocess_face_roi,
)


def test_preprocess_face_roi_parity_with_eval_transform() -> None:
    gray = np.arange(48 * 48, dtype=np.uint8).reshape(48, 48) % 255
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    expected = get_eval_transform(48)(Image.fromarray(gray, mode="L")).unsqueeze(0)
    got_gray = preprocess_face_roi(gray, img_size=48)
    got_bgr = preprocess_face_roi(bgr, img_size=48)

    assert got_gray.shape == (1, 1, 48, 48)
    assert got_bgr.shape == (1, 1, 48, 48)
    assert torch.allclose(got_gray, expected)
    assert torch.allclose(got_bgr, expected)


def test_preprocess_face_roi_invalid_input() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        preprocess_face_roi(np.array([], dtype=np.uint8))
    with pytest.raises(ValueError, match="Unsupported face_image shape"):
        preprocess_face_roi(np.zeros((48, 48, 4), dtype=np.uint8))
    with pytest.raises(ValueError, match="dtype uint8"):
        preprocess_face_roi(np.zeros((48, 48), dtype=np.float32))


def test_probability_smoother_ema_convergence() -> None:
    smoother = ProbabilitySmoother(alpha=0.5, max_distance=100.0, max_missed=2)
    box = [(10, 10, 50, 50)]
    p0 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    p1 = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    first = smoother.smooth(box, [p0])[0]
    assert np.allclose(first, p0)

    second = smoother.smooth(box, [p1])[0]
    assert np.allclose(second, np.array([0.5, 0.5, 0.0], dtype=np.float32))

    # A brief single-frame miss keeps the track alive (grace period).
    assert smoother.smooth([], []) == []
    after_brief_miss = smoother.smooth(box, [p1])[0]
    assert np.allclose(after_brief_miss, np.array([0.25, 0.75, 0.0], dtype=np.float32))

    # Exceeding max_missed drops the track cleanly.
    for _ in range(3):
        assert smoother.smooth([], []) == []
    after_drop = smoother.smooth(box, [p1])[0]
    assert np.allclose(after_drop, p1)


def test_extract_face_gray_downsampling() -> None:
    large = np.full((120, 120, 3), 100, dtype=np.uint8)
    out = extract_face_gray(large, img_size=48)
    assert out.shape == (48, 48)
    assert out.dtype == np.uint8


def test_auto_expose_gray_brightens_dark_and_preserves_well_lit() -> None:
    dark = np.clip(np.linspace(10, 60, 48 * 48, dtype=np.float32).reshape(48, 48), 0, 255).astype(
        np.uint8
    )
    exposed = auto_expose_gray(dark)
    assert exposed.shape == (48, 48)
    assert exposed.dtype == np.uint8
    assert float(exposed.mean()) > 90.0

    well_lit = np.linspace(10, 245, 48 * 48, dtype=np.float32).reshape(48, 48).astype(np.uint8)
    assert np.array_equal(auto_expose_gray(well_lit), well_lit)


def test_face_detector_filters_dark_and_tiny_artifacts() -> None:
    detector = FaceDetector(
        min_roi_brightness=15.0,
        min_roi_std=12.0,
        min_relative_area=0.20,
        max_faces=1,
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # Place a dark low-contrast box and a bright textured primary + tiny secondary box.
    frame[100:340, 220:460] = 140
    frame[100:340:2, 220:460] = 180
    frame[360:420, 40:100] = 12
    detections = np.array([[220, 100, 240, 240], [40, 360, 60, 60], [500, 360, 50, 50]])
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    filtered = detector._filter_boxes(detections, gray)
    assert len(filtered) == 1
    assert filtered[0][2] == 240


def test_face_detector_keeps_dark_faces_by_default() -> None:
    detector = FaceDetector()
    gray = np.full((480, 640), 10, dtype=np.uint8)
    gray[100:340, 220:460] = 14  # very dark, low-contrast real face region
    kept = detector._filter_boxes(np.array([[220, 100, 240, 240]]), gray)
    assert len(kept) == 1


def test_face_detector_temporal_hold_and_ghost_rejection() -> None:
    detector = FaceDetector(hold_frames=2, box_smoothing=0.0)
    face = (200, 100, 240, 240)
    ghost = (20, 380, 70, 70)

    assert detector._temporal_filter([face]) == [face]
    # A sudden tiny non-overlapping detection is treated as a ghost -> hold the face.
    assert detector._temporal_filter([ghost]) == [face]
    # Brief misses keep the last face box.
    assert detector._temporal_filter([]) == [face]
    # Exceeding hold_frames drops the track.
    assert detector._temporal_filter([]) == []
    detector.reset()
    assert detector._temporal_filter([ghost]) == [ghost]


def test_predictor_and_annotation(tmp_path: Path) -> None:
    cfg = ABLATION_EXPERIMENTS["baseline"].model
    model = build_model(cfg)
    ckpt_path = save_checkpoint(
        path=tmp_path / "test_model.pt",
        model=model,
        model_config=cfg,
        class_names=sorted(FER_CLASSES),
        experiment_name="baseline",
        epoch=1,
        best_val_acc=0.5,
        best_val_macro_f1=0.45,
    )

    detector = FaceDetector()
    assert detector.detect(np.zeros((120, 120, 3), dtype=np.uint8)) == []

    predictor = FacialExpressionPredictor(
        checkpoint_path=ckpt_path,
        device=torch.device("cpu"),
        detector=detector,
    )

    roi = np.full((64, 64, 3), 40, dtype=np.uint8)
    label, conf, prob_map = predictor.predict_roi(roi, use_tta=True, auto_light=True)
    assert label in FER_CLASSES
    assert 0.0 <= conf <= 1.0
    assert pytest.approx(sum(prob_map.values()), abs=1e-5) == 1.0
    assert predictor.last_roi_gray is not None and predictor.last_roi_gray.shape == (48, 48)

    _, _, raw_probs = predictor.predict_roi(roi, use_tta=False, auto_light=False)
    assert pytest.approx(sum(raw_probs.values()), abs=1e-5) == 1.0

    # Test neutral resting-face calibration lifecycle.
    assert not predictor.has_baseline
    predictor.set_neutral_baseline(np.array([0.05, 0.05, 0.05, 0.1, 0.55, 0.15, 0.05]))
    assert predictor.has_baseline
    _, _, cal_probs = predictor.predict_roi(roi, use_tta=False, apply_calibration=True)
    assert pytest.approx(sum(cal_probs.values()), abs=1e-5) == 1.0
    predictor.clear_neutral_baseline()
    assert not predictor.has_baseline

    # Inject a fake detection on a synthetic frame to verify annotate_frame end-to-end.
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    pred = ExpressionPrediction(
        label=label,
        confidence=conf,
        probabilities=prob_map,
        box=(120, 90, 140, 140),
    )
    annotated = annotate_frame(
        frame_bgr=frame,
        predictions=[pred],
        fps=24.5,
        device_label="cpu",
        model_name="baseline",
        smoothing_on=True,
        show_probs=True,
        recording=True,
        tta_on=True,
        auto_light=True,
        calibrated=True,
        preview_roi=predictor.last_roi_gray,
    )
    assert annotated.shape == frame.shape
    assert annotated.dtype == np.uint8
    assert not np.array_equal(annotated, frame)
