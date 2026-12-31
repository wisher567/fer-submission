"""Real-time face detection, CNN expression prediction, TTA, smoothing, and frame annotation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn

from fer.trainer import load_checkpoint
from fer.transforms import extract_face_gray, preprocess_face_roi

# Distinct BGR colors per expression class for OpenCV overlays.
CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "angry": (60, 60, 235),
    "disgust": (60, 175, 110),
    "fear": (200, 90, 210),
    "happy": (45, 200, 95),
    "neutral": (210, 170, 60),
    "sad": (220, 120, 55),
    "surprise": (45, 195, 245),
}
DEFAULT_COLOR_BGR: tuple[int, int, int] = (200, 200, 200)


@dataclass(frozen=True)
class ExpressionPrediction:
    """Single detected face expression prediction."""

    label: str
    confidence: float
    probabilities: dict[str, float]
    box: tuple[int, int, int, int]


class ProbabilitySmoother:
    """Exponential moving average smoother over per-face probability vectors."""

    def __init__(
        self,
        alpha: float = 0.4,
        max_distance: float = 120.0,
        max_missed: int = 6,
    ) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError("alpha must be in (0.0, 1.0].")
        if max_distance <= 0.0:
            raise ValueError("max_distance must be > 0.")
        if max_missed < 0:
            raise ValueError("max_missed must be >= 0.")
        self.alpha = alpha
        self.max_distance = max_distance
        self.max_missed = max_missed
        # Each track stores (center_xy, smoothed_probs, missed_frames).
        self._tracks: list[tuple[tuple[float, float], np.ndarray, int]] = []

    def reset(self) -> None:
        """Clear all tracked face states."""
        self._tracks.clear()

    def smooth(
        self,
        boxes: list[tuple[int, int, int, int]],
        prob_vectors: list[np.ndarray],
    ) -> list[np.ndarray]:
        """Match detections to prior tracks by nearest centroid and apply EMA with grace period."""
        if not boxes:
            kept = [
                (center, probs, missed + 1)
                for center, probs, missed in self._tracks
                if missed + 1 <= self.max_missed
            ]
            self._tracks = kept
            return []

        new_tracks: list[tuple[tuple[float, float], np.ndarray, int]] = []
        used_indices: set[int] = set()
        smoothed_outputs: list[np.ndarray] = []

        for box, probs in zip(boxes, prob_vectors, strict=True):
            x, y, w, h = box
            center = (x + w * 0.5, y + h * 0.5)
            probs_arr = np.asarray(probs, dtype=np.float32).copy()

            best_idx = -1
            best_dist = self.max_distance
            for idx, (prev_center, _, _) in enumerate(self._tracks):
                if idx in used_indices:
                    continue
                dist = float(np.hypot(center[0] - prev_center[0], center[1] - prev_center[1]))
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx

            if best_idx >= 0:
                used_indices.add(best_idx)
                prev_probs = self._tracks[best_idx][1]
                smoothed = self.alpha * probs_arr + (1.0 - self.alpha) * prev_probs
                total = float(smoothed.sum())
                if total > 0.0:
                    smoothed = smoothed / total
            else:
                smoothed = probs_arr

            new_tracks.append((center, smoothed, 0))
            smoothed_outputs.append(smoothed)

        # Keep briefly unmatched tracks so a single dropped frame does not reset EMA state.
        for idx, (prev_center, prev_probs, missed) in enumerate(self._tracks):
            if idx not in used_indices and missed + 1 <= self.max_missed:
                new_tracks.append((prev_center, prev_probs, missed + 1))

        self._tracks = new_tracks
        return smoothed_outputs


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return float(inter) / float(union) if union > 0 else 0.0


class FaceDetector:
    """Low-light-robust dual Haar Cascade face detector with ghost-box and temporal filtering.

    Ghost boxes are rejected by *relative size* (much smaller than the primary face) and by
    temporal consistency (a sudden small detection far from the tracked face is ignored),
    rather than by absolute brightness, so genuine faces in dark rooms are kept.
    """

    def __init__(
        self,
        scale_factor: float = 1.1,
        min_neighbors: int = 5,
        min_size: tuple[int, int] = (48, 48),
        pad_ratio: float = 0.0,
        y_shift_ratio: float = 0.03,
        min_face_ratio: float = 0.14,
        min_roi_brightness: float = 0.0,
        min_roi_std: float = 0.0,
        min_relative_area: float = 0.20,
        max_faces: int | None = None,
        hold_frames: int = 8,
        box_smoothing: float = 0.5,
        cascade_path: str | None = None,
        fallback_cascade_path: str | None = None,
    ) -> None:
        if scale_factor <= 1.0:
            raise ValueError("scale_factor must be > 1.0.")
        if min_neighbors < 0:
            raise ValueError("min_neighbors must be >= 0.")
        if pad_ratio < 0.0:
            raise ValueError("pad_ratio must be >= 0.0.")
        if not (0.0 <= min_face_ratio < 1.0):
            raise ValueError("min_face_ratio must be in [0.0, 1.0).")
        if min_roi_brightness < 0.0:
            raise ValueError("min_roi_brightness must be >= 0.0.")
        if min_roi_std < 0.0:
            raise ValueError("min_roi_std must be >= 0.0.")
        if not (0.0 <= min_relative_area <= 1.0):
            raise ValueError("min_relative_area must be in [0.0, 1.0].")
        if max_faces is not None and max_faces < 1:
            raise ValueError("max_faces must be >= 1 or None.")
        if hold_frames < 0:
            raise ValueError("hold_frames must be >= 0.")
        if not (0.0 <= box_smoothing < 1.0):
            raise ValueError("box_smoothing must be in [0.0, 1.0).")

        haar_dir = Path(cv2.data.haarcascades)
        xml_path = cascade_path or str(haar_dir / "haarcascade_frontalface_default.xml")
        self.cascade = cv2.CascadeClassifier(xml_path)
        if self.cascade.empty():
            raise RuntimeError(f"Failed to load OpenCV Haar cascade from '{xml_path}'.")

        fb_path = fallback_cascade_path or str(haar_dir / "haarcascade_frontalface_alt2.xml")
        fb_cascade = cv2.CascadeClassifier(fb_path)
        self.fallback_cascade: cv2.CascadeClassifier | None = (
            None if fb_cascade.empty() else fb_cascade
        )

        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size
        self.pad_ratio = pad_ratio
        self.y_shift_ratio = y_shift_ratio
        self.min_face_ratio = min_face_ratio
        self.min_roi_brightness = min_roi_brightness
        self.min_roi_std = min_roi_std
        self.min_relative_area = min_relative_area
        self.max_faces = max_faces
        self.hold_frames = hold_frames
        self.box_smoothing = box_smoothing
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._last_boxes: list[tuple[int, int, int, int]] = []
        self._missed = 0

    def reset(self) -> None:
        """Clear temporal tracking state."""
        self._last_boxes = []
        self._missed = 0

    @staticmethod
    def _enhance_for_detection(gray: np.ndarray) -> np.ndarray:
        """Brighten dark frames with gamma before CLAHE so Haar features become visible."""
        mean_val = float(gray.mean())
        if mean_val < 90.0:
            norm_mean = max(mean_val / 255.0, 0.03)
            gamma = float(np.clip(np.log(0.45) / np.log(norm_mean), 0.3, 1.0))
            lut = np.array(
                [np.clip(((i / 255.0) ** gamma) * 255.0, 0, 255) for i in range(256)],
                dtype=np.uint8,
            )
            gray = cv2.LUT(gray, lut)
        return gray

    def _temporal_filter(
        self, boxes: list[tuple[int, int, int, int]]
    ) -> list[tuple[int, int, int, int]]:
        """Hold the tracked face through brief misses and reject sudden small ghost boxes."""
        if not self._last_boxes:
            if boxes:
                self._last_boxes = boxes
                self._missed = 0
            return boxes

        primary_prev = self._last_boxes[0]
        prev_area = float(primary_prev[2] * primary_prev[3])

        if boxes:
            primary = boxes[0]
            overlaps = _box_iou(primary, primary_prev) > 0.1
            much_smaller = (primary[2] * primary[3]) < 0.35 * prev_area
            # A sudden small detection that does not overlap the tracked face is a ghost.
            if much_smaller and not overlaps and self._missed < self.hold_frames:
                boxes = []

        if not boxes:
            self._missed += 1
            if self._missed <= self.hold_frames:
                return list(self._last_boxes)
            self._last_boxes = []
            return []

        # Smooth primary box coordinates to reduce jitter when it overlaps the tracked face.
        primary = boxes[0]
        if self.box_smoothing > 0.0 and _box_iou(primary, primary_prev) > 0.3:
            a = self.box_smoothing
            primary = tuple(  # type: ignore[assignment]
                int(round(a * p + (1.0 - a) * c))
                for p, c in zip(primary_prev, primary, strict=True)
            )
            boxes = [primary, *boxes[1:]]

        self._last_boxes = boxes
        self._missed = 0
        return boxes

    def _filter_boxes(
        self,
        detections: Any,
        gray: np.ndarray,
    ) -> list[tuple[int, int, int, int]]:
        if len(detections) == 0:
            return []

        height, width = gray.shape[:2]
        boxes: list[tuple[int, int, int, int]] = []
        for x, y, w, h in detections:
            pad_x = int(w * self.pad_ratio)
            pad_y = int(h * self.pad_ratio)
            y_shift = int(h * self.y_shift_ratio)
            x1 = max(0, int(x) - pad_x)
            y1 = max(0, int(y) - pad_y + y_shift)
            x2 = min(width, int(x) + int(w) + pad_x)
            y2 = min(height, int(y) + int(h) + pad_y + y_shift)
            if x2 <= x1 or y2 <= y1:
                continue

            roi = gray[y1:y2, x1:x2]
            if float(roi.mean()) < self.min_roi_brightness:
                continue
            if float(roi.std()) < self.min_roi_std:
                continue
            boxes.append((x1, y1, x2 - x1, y2 - y1))

        if not boxes:
            return []

        # Order largest face first and drop tiny background artifacts relative to primary face.
        boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
        primary_area = float(boxes[0][2] * boxes[0][3])
        boxes = [b for b in boxes if (b[2] * b[3]) >= self.min_relative_area * primary_area]
        if self.max_faces is not None:
            boxes = boxes[: self.max_faces]
        return boxes

    def detect(
        self, frame_bgr: np.ndarray, use_tracking: bool = True
    ) -> list[tuple[int, int, int, int]]:
        """Detect frontal faces and return clamped ``(x, y, w, h)`` bounding boxes."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        boxes = self._detect_raw(frame_bgr)
        return self._temporal_filter(boxes) if use_tracking else boxes

    def _detect_raw(self, frame_bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
        if frame_bgr.ndim == 3 and frame_bgr.shape[2] == 3:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        elif frame_bgr.ndim == 3 and frame_bgr.shape[2] == 1:
            gray = frame_bgr[:, :, 0]
        else:
            gray = frame_bgr
        if gray.dtype != np.uint8:
            raise ValueError(f"Expected uint8 frame for face detection, got {gray.dtype}.")

        height, width = gray.shape[:2]
        min_dim = min(height, width)
        eff_w = min(min_dim, max(self.min_size[0], int(min_dim * self.min_face_ratio)))
        eff_h = min(min_dim, max(self.min_size[1], int(min_dim * self.min_face_ratio)))
        eff_min_size = (eff_w, eff_h)

        # Gamma-lift dark frames, then local CLAHE (avoids global noise amplification).
        gray_det = self._clahe.apply(self._enhance_for_detection(gray))
        detections = self.cascade.detectMultiScale(
            gray_det,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=eff_min_size,
        )
        boxes = self._filter_boxes(detections, gray)
        if not boxes and self.fallback_cascade is not None:
            fb_detections = self.fallback_cascade.detectMultiScale(
                gray_det,
                scaleFactor=self.scale_factor,
                minNeighbors=max(4, self.min_neighbors - 1),
                minSize=eff_min_size,
            )
            boxes = self._filter_boxes(fb_detections, gray)
        return boxes


class FacialExpressionPredictor:
    """Self-contained checkpoint loader and real-time facial expression predictor."""

    def __init__(
        self,
        checkpoint_path: Path | str,
        device: torch.device,
        detector: FaceDetector | None = None,
        smooth_alpha: float = 0.4,
        use_tta: bool = True,
        auto_light: bool = True,
        baseline_gamma: float = 0.5,
    ) -> None:
        self.device = device
        self.model: nn.Module
        metadata: dict[str, Any]
        self.model, metadata = load_checkpoint(checkpoint_path, device=device)
        self.class_names: list[str] = list(metadata["class_names"])
        self.img_size: int = int(metadata["img_size"])
        self.experiment_name: str = str(metadata.get("experiment_name", "unknown"))
        self.val_accuracy: float | None = metadata.get("best_val_acc")
        self.detector = detector or FaceDetector()
        self.smoother = ProbabilitySmoother(alpha=smooth_alpha)
        self.use_tta = use_tta
        self.auto_light = auto_light
        self._baseline_gamma = baseline_gamma
        self._neutral_baseline: np.ndarray | None = None
        self.last_roi_gray: np.ndarray | None = None

    @property
    def has_baseline(self) -> bool:
        """Return ``True`` if resting-face calibration is active."""
        return self._neutral_baseline is not None

    def set_neutral_baseline(self, probs: np.ndarray) -> None:
        """Set a resting-face baseline probability vector to gently re-center predictions."""
        arr = np.asarray(probs, dtype=np.float32)
        if arr.shape != (len(self.class_names),):
            raise ValueError(
                f"Baseline shape {arr.shape} does not match num_classes={len(self.class_names)}."
            )
        self._neutral_baseline = np.clip(arr, 0.05, 0.95)

    def clear_neutral_baseline(self) -> None:
        """Disable resting-face baseline calibration."""
        self._neutral_baseline = None

    def _apply_baseline_calibration(self, probs: np.ndarray) -> np.ndarray:
        if self._neutral_baseline is None:
            return probs
        adjusted = np.clip(probs, 1e-4, 1.0) / (self._neutral_baseline**self._baseline_gamma)
        total = float(adjusted.sum())
        return adjusted / total if total > 0.0 else probs

    @torch.no_grad()
    def _forward_probs(self, batch: torch.Tensor, use_tta: bool) -> np.ndarray:
        if use_tta:
            flipped = torch.flip(batch, dims=[3])
            stacked = torch.cat([batch, flipped], dim=0).to(self.device)
            probs_all = torch.softmax(self.model(stacked), dim=1)
            n = batch.size(0)
            probs_batch = 0.5 * (probs_all[:n] + probs_all[n:])
        else:
            probs_batch = torch.softmax(self.model(batch.to(self.device)), dim=1)
        return probs_batch.cpu().numpy()

    @torch.no_grad()
    def predict_roi(
        self,
        face_image: np.ndarray,
        use_tta: bool | None = None,
        auto_light: bool | None = None,
        apply_calibration: bool = False,
    ) -> tuple[str, float, dict[str, float]]:
        """Predict expression probabilities for a single cropped face ROI."""
        tta = self.use_tta if use_tta is None else use_tta
        light = self.auto_light if auto_light is None else auto_light
        self.last_roi_gray = extract_face_gray(
            face_image, img_size=self.img_size, auto_expose=light
        )
        tensor = preprocess_face_roi(face_image, img_size=self.img_size, auto_expose=light)
        probs = self._forward_probs(tensor, use_tta=tta)[0]
        if apply_calibration:
            probs = self._apply_baseline_calibration(probs)
        best_idx = int(np.argmax(probs))
        prob_map = {name: float(probs[i]) for i, name in enumerate(self.class_names)}
        return self.class_names[best_idx], float(probs[best_idx]), prob_map

    @torch.no_grad()
    def predict_frame(
        self,
        frame_bgr: np.ndarray,
        smooth: bool = True,
        use_tta: bool | None = None,
        auto_light: bool | None = None,
        return_raw_primary: bool = False,
    ) -> list[ExpressionPrediction] | tuple[list[ExpressionPrediction], np.ndarray | None]:
        """Detect faces in a BGR frame and return expression predictions for each face."""
        tta = self.use_tta if use_tta is None else use_tta
        light = self.auto_light if auto_light is None else auto_light
        boxes = self.detector.detect(frame_bgr)
        if not boxes:
            self.last_roi_gray = None
            if smooth:
                self.smoother.smooth([], [])
            return ([], None) if return_raw_primary else []

        tensors = []
        for idx, (x, y, w, h) in enumerate(boxes):
            roi = frame_bgr[y : y + h, x : x + w]
            if idx == 0:
                self.last_roi_gray = extract_face_gray(
                    roi, img_size=self.img_size, auto_expose=light
                )
            tensors.append(preprocess_face_roi(roi, img_size=self.img_size, auto_expose=light))

        batch = torch.cat(tensors, dim=0)
        probs_batch = self._forward_probs(batch, use_tta=tta)
        raw_primary = probs_batch[0].copy()

        raw_vectors = [self._apply_baseline_calibration(probs_batch[i]) for i in range(len(boxes))]
        final_vectors = self.smoother.smooth(boxes, raw_vectors) if smooth else raw_vectors

        predictions: list[ExpressionPrediction] = []
        for box, probs in zip(boxes, final_vectors, strict=True):
            best_idx = int(np.argmax(probs))
            prob_map = {name: float(probs[i]) for i, name in enumerate(self.class_names)}
            predictions.append(
                ExpressionPrediction(
                    label=self.class_names[best_idx],
                    confidence=float(probs[best_idx]),
                    probabilities=prob_map,
                    box=box,
                )
            )
        if return_raw_primary:
            return predictions, raw_primary
        return predictions


def _draw_probability_panel(
    canvas: np.ndarray,
    prediction: ExpressionPrediction,
) -> None:
    """Draw translucent right-side probability bar panel for the primary face."""
    h, w = canvas.shape[:2]
    panel_w = min(230, max(180, int(w * 0.28)))
    panel_h = 34 + len(prediction.probabilities) * 26 + 12
    x1 = max(8, w - panel_w - 10)
    y1 = 10
    x2 = w - 10
    y2 = min(h - 32, y1 + panel_h)

    overlay = canvas.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (24, 24, 24), -1)
    cv2.addWeighted(overlay, 0.68, canvas, 0.32, 0, canvas)

    cv2.putText(
        canvas,
        "Class Probabilities",
        (x1 + 10, y1 + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )

    sorted_items = sorted(prediction.probabilities.items(), key=lambda kv: kv[1], reverse=True)
    bar_x = x1 + 88
    bar_max_w = max(40, (x2 - 12) - bar_x)
    for i, (cls_name, prob) in enumerate(sorted_items):
        row_y = y1 + 44 + i * 26
        if row_y + 10 > y2:
            break
        color = CLASS_COLORS_BGR.get(cls_name.lower(), DEFAULT_COLOR_BGR)
        cv2.putText(
            canvas,
            cls_name.capitalize()[:8],
            (x1 + 10, row_y + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )
        cv2.rectangle(canvas, (bar_x, row_y - 8), (bar_x + bar_max_w, row_y + 6), (60, 60, 60), -1)
        fill_w = int(bar_max_w * np.clip(prob, 0.0, 1.0))
        cv2.rectangle(canvas, (bar_x, row_y - 8), (bar_x + fill_w, row_y + 6), color, -1)
        cv2.putText(
            canvas,
            f"{prob * 100:4.1f}%",
            (bar_x + 4, row_y + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )


def _draw_input_preview(canvas: np.ndarray, roi_gray: np.ndarray) -> None:
    """Draw a magnified grayscale thumbnail of the exact face crop fed to the CNN."""
    h, w = canvas.shape[:2]
    size = 96
    if w < size + 24 or h < size + 56:
        return
    thumb = cv2.resize(roi_gray, (size, size), interpolation=cv2.INTER_NEAREST)
    thumb_bgr = cv2.cvtColor(thumb, cv2.COLOR_GRAY2BGR)
    x2 = w - 10
    x1 = x2 - size
    y2 = h - 34
    y1 = y2 - size
    canvas[y1:y2, x1:x2] = thumb_bgr
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (220, 220, 220), 1)
    cv2.putText(
        canvas,
        f"CNN {roi_gray.shape[0]}x{roi_gray.shape[1]}",
        (x1, max(12, y1 - 5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )


def annotate_frame(
    frame_bgr: np.ndarray,
    predictions: list[ExpressionPrediction],
    fps: float = 0.0,
    device_label: str = "cpu",
    model_name: str = "model",
    smoothing_on: bool = True,
    show_probs: bool = True,
    recording: bool = False,
    tta_on: bool = True,
    auto_light: bool = True,
    calibrated: bool = False,
    calibrating_msg: str | None = None,
    preview_roi: np.ndarray | None = None,
) -> np.ndarray:
    """Render bounding boxes, confidence badges, HUD, probability panel, and disclaimer."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    for pred in predictions:
        x, y, bw, bh = pred.box
        color = CLASS_COLORS_BGR.get(pred.label.lower(), DEFAULT_COLOR_BGR)
        cv2.rectangle(canvas, (x, y), (x + bw, y + bh), color, 2)

        badge_text = f"{pred.label.capitalize()} {pred.confidence * 100:.1f}%"
        (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
        badge_y1 = max(0, y - th - 12)
        badge_y2 = badge_y1 + th + 10
        cv2.rectangle(canvas, (x, badge_y1), (min(w, x + tw + 10), badge_y2), color, -1)
        cv2.putText(
            canvas,
            badge_text,
            (x + 5, badge_y2 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (15, 15, 15),
            2,
            cv2.LINE_AA,
        )

    if show_probs and predictions and w >= 200 and h >= 220:
        _draw_probability_panel(canvas, predictions[0])

    if preview_roi is not None:
        _draw_input_preview(canvas, preview_roi)

    flags = [
        f"FPS: {fps:.1f}",
        device_label.upper(),
        f"S:{'ON' if smoothing_on else 'OFF'}",
        f"TTA:{'ON' if tta_on else 'OFF'}",
        f"L:{'ON' if auto_light else 'OFF'}",
    ]
    if calibrated:
        flags.append("CAL")
    if recording:
        flags.append("REC")
    status = " | ".join(flags)
    (status_w, _), _ = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
    hud_w = min(w, max(340, status_w + 24))

    hud_overlay = canvas.copy()
    cv2.rectangle(hud_overlay, (0, 0), (hud_w, 54), (20, 20, 20), -1)
    cv2.rectangle(hud_overlay, (0, max(0, h - 28)), (w, h), (20, 20, 20), -1)
    cv2.addWeighted(hud_overlay, 0.6, canvas, 0.4, 0, canvas)

    cv2.putText(
        canvas,
        status,
        (10, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    subtitle = calibrating_msg if calibrating_msg else f"Model: {model_name}"
    subtitle_color = (80, 220, 255) if calibrating_msg else (210, 210, 210)
    cv2.putText(
        canvas,
        subtitle,
        (10, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        subtitle_color,
        1,
        cv2.LINE_AA,
    )

    disclaimer = (
        "Visible expression only | [q]uit [s]mooth [t]ta [l]ight [b]cal [p]robs [v]iew [c]ap [r]ec"
    )
    cv2.putText(
        canvas,
        disclaimer,
        (10, max(16, h - 9)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.39,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )

    return canvas
