"""Shared image validation, quality checks, and preprocessing helpers.

Used by both inference (app.py) and offline checks so training and serving
stay consistent (Slide 10 & Slide 15). Works with or without OpenCV installed
(falls back to an equivalent pure-NumPy Laplacian variance calculation).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

try:
    import cv2  # type: ignore
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_IMG_SIZE = (224, 224)
DEFAULT_MIN_SIDE = 100
DEFAULT_BLUR_THRESHOLD = 35.0
DEFAULT_LOW_BRIGHTNESS = 30.0
DEFAULT_HIGH_BRIGHTNESS = 235.0


@dataclass
class QualityResult:
    passed: bool
    width: int
    height: int
    blur_score: float
    mean_brightness: float
    warnings: list[str]


def compute_blur_score(rgb: Image.Image) -> float:
    """Measure sharpness via variance of the discrete Laplacian."""
    gray = np.asarray(rgb.convert("L"), dtype=np.float64)
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    if _HAS_CV2:
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(np.var(lap))


def load_rgb_image(source: Any) -> Image.Image:
    """Decode an image path or file-like upload into an oriented RGB PIL Image."""
    with Image.open(source) as im:
        im = ImageOps.exif_transpose(im)
        return im.convert("RGB")


def check_image_quality(
    rgb: Image.Image,
    min_side: int = DEFAULT_MIN_SIDE,
    blur_threshold: float = DEFAULT_BLUR_THRESHOLD,
    low_brightness: float = DEFAULT_LOW_BRIGHTNESS,
    high_brightness: float = DEFAULT_HIGH_BRIGHTNESS,
) -> QualityResult:
    """Run basic clarity, resolution, and exposure checks before inference."""
    w, h = rgb.size
    blur = compute_blur_score(rgb)
    mean_b = float(np.asarray(rgb.convert("L"), dtype=np.float64).mean())
    warnings: list[str] = []

    if min(w, h) < min_side:
        warnings.append(
            f"Image resolution is very low ({w}×{h}px). Upload a clearer photo at least {min_side}×{min_side}px."
        )
    if blur < blur_threshold:
        warnings.append(
            f"Image appears blurry (sharpness score {blur:.1f} < {blur_threshold:.0f}). Hold the camera steady and refocus."
        )
    if mean_b < low_brightness:
        warnings.append(
            f"Image is very dark (mean brightness {mean_b:.0f}/255). Try photographing in brighter, even daylight."
        )
    elif mean_b > high_brightness:
        warnings.append(
            f"Image is overexposed (mean brightness {mean_b:.0f}/255). Reduce glare or direct flash."
        )

    return QualityResult(
        passed=len(warnings) == 0,
        width=w,
        height=h,
        blur_score=blur,
        mean_brightness=mean_b,
        warnings=warnings,
    )


def preprocess_for_model(
    rgb: Image.Image,
    img_size: tuple[int, int] = DEFAULT_IMG_SIZE,
    norm_mode: str = "mobilenet_v2",
) -> np.ndarray:
    """Resize RGB image to model input tensor matching the exact training scaling.

    norm_mode:
        - "mobilenet_v2": scales pixels from [0, 255] to [-1, 1]
        - "rescale_01":   scales pixels from [0, 255] to [0, 1]
        - "none":         leaves float32 pixels in [0, 255] (if model has internal Rescaling)
    """
    resized = rgb.resize(img_size, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)

    if norm_mode == "mobilenet_v2":
        arr = (arr / 127.5) - 1.0
    elif norm_mode == "rescale_01":
        arr = arr / 255.0
    elif norm_mode == "none":
        pass
    else:
        raise ValueError(f"Unknown normalization mode: {norm_mode!r}")

    return np.expand_dims(arr, axis=0)


def load_json(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))
