"""Shared preprocessing transforms for training, evaluation, and real-time inference."""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

NORM_MEAN: tuple[float, ...] = (0.5,)
NORM_STD: tuple[float, ...] = (0.5,)


@lru_cache(maxsize=8)
def get_eval_transform(img_size: int = 48) -> transforms.Compose:
    """Return deterministic evaluation/serving transform pipeline."""
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
        ]
    )


def get_train_transform(
    img_size: int = 48,
    augment: bool = False,
    strong_augment: bool = False,
) -> transforms.Compose:
    """Return training transform pipeline with optional geometric/photometric augmentation."""
    if not augment and not strong_augment:
        return get_eval_transform(img_size=img_size)
    if strong_augment:
        return transforms.Compose(
            [
                transforms.Grayscale(num_output_channels=1),
                transforms.RandomResizedCrop(
                    size=img_size,
                    scale=(0.84, 1.0),
                    ratio=(0.9, 1.1),
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=12),
                transforms.ColorJitter(brightness=0.25, contrast=0.25),
                transforms.ToTensor(),
                transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
                transforms.RandomErasing(p=0.2, scale=(0.02, 0.12)),
            ]
        )
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.RandomAffine(
                degrees=0,
                translate=(0.08, 0.08),
                scale=(0.92, 1.08),
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.12)),
        ]
    )


def _to_grayscale_uint8(face_image: np.ndarray) -> np.ndarray:
    """Validate and convert a BGR/grayscale uint8 image array to 2D grayscale."""
    if not isinstance(face_image, np.ndarray) or face_image.size == 0:
        raise ValueError("face_image must be a non-empty NumPy array.")
    if face_image.dtype != np.uint8:
        raise ValueError(f"face_image must have dtype uint8, got {face_image.dtype}.")

    if face_image.ndim == 3 and face_image.shape[2] == 3:
        return cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
    if face_image.ndim == 3 and face_image.shape[2] == 1:
        return face_image[:, :, 0]
    if face_image.ndim == 2:
        return face_image
    raise ValueError(
        f"Unsupported face_image shape {face_image.shape}. Expected (H, W) or (H, W, 3)."
    )


def auto_expose_gray(gray: np.ndarray, target_mean: float = 122.0) -> np.ndarray:
    """Gently brighten and stretch compressed low-light face crops toward FER2013 exposure.

    Well-lit crops (``mean >= 105`` and ``p98 - p2 >= 150``) are returned untouched so
    normal lighting preserves full training parity.
    """
    p2, p98 = np.percentile(gray, (2, 98))
    contrast = float(p98 - p2)
    mean_val = float(gray.mean())

    if mean_val >= 105.0 and contrast >= 150.0:
        return gray

    out = gray
    if contrast < 170.0:
        denom = max(contrast, 15.0)
        stretched = (out.astype(np.float32) - float(p2)) * (235.0 / denom) + 10.0
        out = np.clip(stretched, 0.0, 255.0).astype(np.uint8)
        mean_val = float(out.mean())

    if mean_val < 105.0:
        norm_mean = max(mean_val / 255.0, 0.08)
        norm_target = float(np.clip(target_mean / 255.0, 0.25, 0.75))
        gamma = float(np.clip(np.log(norm_target) / np.log(norm_mean), 0.45, 1.0))
        lut = np.array(
            [np.clip(((i / 255.0) ** gamma) * 255.0, 0.0, 255.0) for i in range(256)],
            dtype=np.uint8,
        )
        out = cv2.LUT(out, lut)

    return out


def extract_face_gray(
    face_image: np.ndarray,
    img_size: int = 48,
    auto_expose: bool = False,
) -> np.ndarray:
    """Convert and resize a cropped face ROI into a ``(img_size, img_size)`` uint8 image.

    Uses ``cv2.INTER_AREA`` when downsampling larger webcam crops to preserve crisp
    edges around eyes, brows, and mouth. Leaves exact ``(img_size, img_size)`` inputs
    untouched for bitwise parity with FER2013 evaluation images unless ``auto_expose=True``.
    """
    gray = _to_grayscale_uint8(face_image)
    h, w = gray.shape[:2]
    if h > img_size or w > img_size:
        gray = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_AREA)
    elif h < img_size or w < img_size:
        gray = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    if auto_expose:
        gray = auto_expose_gray(gray)
    return gray


def preprocess_face_roi(
    face_image: np.ndarray,
    img_size: int = 48,
    auto_expose: bool = False,
) -> torch.Tensor:
    """Preprocess a cropped face ROI into a batched tensor matching evaluation transforms.

    Args:
        face_image: Grayscale ``(H, W)`` or OpenCV BGR ``(H, W, 3)`` uint8 image array.
        img_size: Spatial target resolution expected by the CNN.
        auto_expose: Apply gentle low-light exposure normalization before scaling.

    Returns:
        Float tensor of shape ``(1, 1, img_size, img_size)``.
    """
    gray = _to_grayscale_uint8(face_image)
    if gray.shape[0] > img_size or gray.shape[1] > img_size:
        gray = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_AREA)
    if auto_expose:
        gray = auto_expose_gray(gray)
    pil_img = Image.fromarray(gray)
    tensor = get_eval_transform(img_size=img_size)(pil_img)
    return tensor.unsqueeze(0)
