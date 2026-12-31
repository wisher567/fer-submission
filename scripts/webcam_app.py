"""Task 3: Real-time OpenCV webcam facial expression recognition application."""

from __future__ import annotations

import argparse
import math
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from fer.inference import (
    ExpressionPrediction,
    FaceDetector,
    FacialExpressionPredictor,
    annotate_frame,
)
from fer.seed import get_device

CALIBRATION_FRAMES = 15


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time webcam, video, or single-image facial expression recognition."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/checkpoints/best_model.pt"),
        help="Path to trained model checkpoint.",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Webcam index (e.g. '0') or path to a video file.",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Run single-image inference instead of opening a webcam stream.",
    )
    parser.add_argument(
        "--save-output",
        type=Path,
        default=None,
        help="Optional output image path (--image mode) or MP4 path (stream mode).",
    )
    parser.add_argument(
        "--no-smooth", action="store_true", help="Disable EMA probability smoothing."
    )
    parser.add_argument(
        "--no-probs", action="store_true", help="Hide right-side probability panel."
    )
    parser.add_argument(
        "--no-tta", action="store_true", help="Disable horizontal-flip test-time augmentation."
    )
    parser.add_argument(
        "--no-auto-light",
        action="store_true",
        help="Disable adaptive low-light exposure normalization on detected face crops.",
    )
    parser.add_argument(
        "--show-input",
        action="store_true",
        help="Show 48x48 grayscale CNN input thumbnail in the corner.",
    )
    parser.add_argument("--smooth-alpha", type=float, default=0.4, help="EMA smoothing alpha.")
    parser.add_argument("--scale-factor", type=float, default=1.1, help="Haar scaleFactor.")
    parser.add_argument("--min-neighbors", type=int, default=5, help="Haar minNeighbors.")
    parser.add_argument(
        "--max-faces",
        type=int,
        default=1,
        help="Max faces to track (default: 1 for single-user demo; 0 for unlimited).",
    )
    parser.add_argument(
        "--pad-ratio",
        type=float,
        default=0.0,
        help="Extra padding around detected face box (default: 0.0 for tight FER2013 framing).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Compute device.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Skip GUI window display (useful for automated video/image processing).",
    )
    return parser.parse_args()


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]


def _imread_unicode(path: Path) -> np.ndarray | None:
    """Read an image safely on Windows even when the path contains non-ASCII characters."""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _imwrite_unicode(path: Path, image: np.ndarray) -> None:
    """Write an image safely on Windows and raise if encoding/writing fails."""
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix if path.suffix else ".png"
    ok, buf = cv2.imencode(suffix, image)
    if not ok:
        raise RuntimeError(f"Failed to encode image for '{path}'.")
    buf.tofile(str(path))


def _run_image_mode(args: argparse.Namespace, predictor: FacialExpressionPredictor) -> None:
    image_path = args.image
    assert image_path is not None
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: '{image_path}'.")
    frame = _imread_unicode(image_path)
    if frame is None:
        raise ValueError(f"Could not decode image from '{image_path}'.")

    tta_on = not args.no_tta
    auto_light = not args.no_auto_light
    t0 = time.perf_counter()
    preds = predictor.predict_frame(frame, smooth=False, use_tta=tta_on, auto_light=auto_light)
    assert isinstance(preds, list)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    fps = 1000.0 / max(elapsed_ms, 1e-3)

    if preds:
        for idx, pred in enumerate(preds, start=1):
            print(f"Face {idx}: {pred.label} ({pred.confidence * 100:.2f}%) box={pred.box}")
    else:
        print(
            "No frontal face detected by Haar Cascade; falling back to full-image ROI prediction."
        )
        label, conf, prob_map = predictor.predict_roi(frame, use_tta=tta_on, auto_light=auto_light)
        print(f"Full image ROI: {label} ({conf * 100:.2f}%)")
        top_items = sorted(prob_map.items(), key=lambda kv: kv[1], reverse=True)[:3]
        print("Top 3:", ", ".join(f"{k}={v * 100:.1f}%" for k, v in top_items))
        h, w = frame.shape[:2]
        preds = [
            ExpressionPrediction(
                label=label,
                confidence=conf,
                probabilities=prob_map,
                box=(0, 0, w, h),
            )
        ]

    annotated = annotate_frame(
        frame_bgr=frame,
        predictions=preds,
        fps=fps,
        device_label=str(predictor.device),
        model_name=predictor.experiment_name,
        smoothing_on=False,
        show_probs=not args.no_probs,
        recording=False,
        tta_on=tta_on,
        auto_light=auto_light,
        calibrated=predictor.has_baseline,
        preview_roi=predictor.last_roi_gray if args.show_input else None,
    )

    out_path = args.save_output or (Path("outputs/captures") / f"image_{_timestamp()}.png")
    _imwrite_unicode(out_path, annotated)
    print(f"Saved annotated image: {out_path}")

    if not args.headless:
        cv2.imshow("FER2013 Real-Time Inference (Single Image)", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def _create_writer(path: Path, frame_shape: tuple[int, int, int], fps: float) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frame_shape[:2]
    safe_fps = 20.0 if (not math.isfinite(fps) or fps <= 0.0) else max(fps, 10.0)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, safe_fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer for '{path}'.")
    return writer


def _run_stream_mode(args: argparse.Namespace, predictor: FacialExpressionPredictor) -> None:
    is_webcam = args.source.isascii() and args.source.isdigit()
    source: int | str = int(args.source) if is_webcam else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source '{args.source}'.")

    smoothing_on = not args.no_smooth
    show_probs = not args.no_probs
    tta_on = not args.no_tta
    auto_light = not args.no_auto_light
    show_input = args.show_input
    calibrating_samples: list[np.ndarray] | None = None

    writer: cv2.VideoWriter | None = None
    recording_path: Path | None = None
    auto_record = args.save_output is not None

    prev_time = time.perf_counter()
    fps_ema = 0.0
    window_name = "FER2013 Real-Time Facial Expression Recognition"

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Mirror live webcam feed for natural user feedback.
            if is_webcam:
                frame = cv2.flip(frame, 1)

            result = predictor.predict_frame(
                frame,
                smooth=smoothing_on,
                use_tta=tta_on,
                auto_light=auto_light,
                return_raw_primary=(calibrating_samples is not None),
            )
            if calibrating_samples is not None:
                preds, raw_primary = result  # type: ignore[misc]
                if raw_primary is not None:
                    calibrating_samples.append(raw_primary)
                    if len(calibrating_samples) >= CALIBRATION_FRAMES:
                        baseline = np.mean(np.stack(calibrating_samples, axis=0), axis=0)
                        predictor.set_neutral_baseline(baseline)
                        predictor.smoother.reset()
                        calibrating_samples = None
                        print("Neutral resting-face calibration complete.")
            else:
                preds = result  # type: ignore[assignment]

            now = time.perf_counter()
            inst_fps = 1.0 / max(now - prev_time, 1e-4)
            prev_time = now
            fps_ema = inst_fps if fps_ema == 0.0 else (0.15 * inst_fps + 0.85 * fps_ema)

            if auto_record and writer is None:
                auto_record = False
                recording_path = Path(args.save_output)
                src_fps = float(cap.get(cv2.CAP_PROP_FPS))
                writer = _create_writer(recording_path, frame.shape, src_fps)
                print(f"Recording output to: {recording_path}")

            cal_msg = (
                f"Calibrating ({len(calibrating_samples)}/{CALIBRATION_FRAMES}) - relax face"
                if calibrating_samples is not None
                else None
            )

            annotated = annotate_frame(
                frame_bgr=frame,
                predictions=preds,
                fps=fps_ema,
                device_label=str(predictor.device),
                model_name=predictor.experiment_name,
                smoothing_on=smoothing_on,
                show_probs=show_probs,
                recording=(writer is not None),
                tta_on=tta_on,
                auto_light=auto_light,
                calibrated=predictor.has_baseline,
                calibrating_msg=cal_msg,
                preview_roi=predictor.last_roi_gray if show_input else None,
            )

            if writer is not None:
                writer.write(annotated)

            if args.headless:
                continue

            cv2.imshow(window_name, annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("s"):
                smoothing_on = not smoothing_on
                if not smoothing_on:
                    predictor.smoother.reset()
                print(f"Probability smoothing: {'ON' if smoothing_on else 'OFF'}")
            elif key == ord("t"):
                tta_on = not tta_on
                print(f"Horizontal-flip TTA: {'ON' if tta_on else 'OFF'}")
            elif key == ord("l"):
                auto_light = not auto_light
                predictor.smoother.reset()
                print(f"Low-light auto-exposure: {'ON' if auto_light else 'OFF'}")
            elif key == ord("b"):
                if predictor.has_baseline:
                    predictor.clear_neutral_baseline()
                    predictor.smoother.reset()
                    calibrating_samples = None
                    print("Neutral baseline calibration: CLEARED")
                else:
                    predictor.clear_neutral_baseline()
                    calibrating_samples = []
                    print("Hold a relaxed neutral face for calibration...")
            elif key == ord("p"):
                show_probs = not show_probs
                print(f"Probability panel: {'ON' if show_probs else 'OFF'}")
            elif key == ord("v"):
                show_input = not show_input
                print(f"CNN input preview: {'ON' if show_input else 'OFF'}")
            elif key == ord("c"):
                cap_path = Path("outputs/captures") / f"capture_{_timestamp()}.png"
                _imwrite_unicode(cap_path, annotated)
                print(f"Saved screenshot: {cap_path}")
            elif key == ord("r"):
                if writer is None:
                    recording_path = Path("outputs/recordings") / f"demo_{_timestamp()}.mp4"
                    writer = _create_writer(recording_path, annotated.shape, max(fps_ema, 15.0))
                    print(f"Started recording: {recording_path}")
                else:
                    writer.release()
                    writer = None
                    print(f"Stopped recording: {recording_path}")
    finally:
        if writer is not None:
            writer.release()
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    max_faces = None if args.max_faces == 0 else max(1, args.max_faces)
    detector = FaceDetector(
        scale_factor=args.scale_factor,
        min_neighbors=args.min_neighbors,
        pad_ratio=args.pad_ratio,
        max_faces=max_faces,
    )
    predictor = FacialExpressionPredictor(
        checkpoint_path=args.checkpoint,
        device=device,
        detector=detector,
        smooth_alpha=args.smooth_alpha,
        use_tta=not args.no_tta,
        auto_light=not args.no_auto_light,
    )
    print(
        f"Loaded model '{predictor.experiment_name}' on {device} "
        f"(classes={predictor.class_names}, img_size={predictor.img_size}, "
        f"tta={'OFF' if args.no_tta else 'ON'}, "
        f"auto_light={'OFF' if args.no_auto_light else 'ON'}, "
        f"max_faces={'unlimited' if max_faces is None else max_faces})"
    )

    if args.image is not None:
        _run_image_mode(args, predictor)
    else:
        _run_stream_mode(args, predictor)


if __name__ == "__main__":
    main()
