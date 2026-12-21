"""Image helpers for the Khmer page demo.

Crops stay in the original pixel grid. Chakkhu's own ``read`` function does the
line resize (grey, 64 px high). Nothing here rewrites Khmer text.
"""
from __future__ import annotations

from pathlib import Path
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageOps


def write_utf8_text(text: str) -> str:
    """Write a UTF-8 transcription for Gradio download without altering Khmer Unicode."""
    fd, path = tempfile.mkstemp(suffix=".txt")
    with open(fd, "w", encoding="utf-8", newline="\n", closefd=True) as handle:
        handle.write(text)
    return path


def load_pil(source) -> Image.Image:
    """Accept a PIL image or a filesystem path. Apply EXIF orientation."""
    if source is None:
        raise ValueError("No image was uploaded.")
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")
        suffix = path.suffix.lower()
        if suffix not in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}:
            raise ValueError(
                f"Unsupported image type '{suffix}'. Upload a PNG, JPG, or JPEG file."
            )
        image = Image.open(path)
    elif isinstance(source, Image.Image):
        image = source
    else:
        raise TypeError("Expected a PIL image or a path to an image file.")
    image = ImageOps.exif_transpose(image)
    return _to_rgb(image)


def _to_rgb(image: Image.Image) -> Image.Image:
    if image.mode == "RGBA":
        background = Image.new("RGB", image.size, (255, 255, 255))
        background.paste(image, mask=image.split()[-1])
        return background
    if image.mode == "RGB":
        return image
    return image.convert("RGB")


def pil_to_bgr(image: Image.Image) -> np.ndarray:
    rgb = np.array(_to_rgb(image))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def bgr_to_pil(image_bgr: np.ndarray) -> Image.Image:
    if image_bgr.ndim == 2:
        return Image.fromarray(image_bgr)
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def rotate_bgr(image_bgr: np.ndarray, degrees: int) -> np.ndarray:
    """Rotate by 0, 90, 180, or 270 degrees clockwise."""
    degrees = int(degrees) % 360
    if degrees == 0:
        return image_bgr
    if degrees == 90:
        return cv2.rotate(image_bgr, cv2.ROTATE_90_CLOCKWISE)
    if degrees == 180:
        return cv2.rotate(image_bgr, cv2.ROTATE_180)
    if degrees == 270:
        return cv2.rotate(image_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError("Rotation must be 0, 90, 180, or 270 degrees.")


def crop_bgr(image_bgr: np.ndarray, x: int, y: int, w: int, h: int) -> np.ndarray | None:
    height, width = image_bgr.shape[:2]
    x1 = max(0, int(x))
    y1 = max(0, int(y))
    x2 = min(width, int(x) + int(w))
    y2 = min(height, int(y) + int(h))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return image_bgr[y1:y2, x1:x2].copy()


def thumbnail_bgr(image_bgr: np.ndarray, height: int = 72) -> Image.Image:
    """Small RGB preview. The recognizer still receives the full crop."""
    h, w = image_bgr.shape[:2]
    if h < 1 or w < 1:
        return bgr_to_pil(image_bgr)
    scale = height / h
    resized = cv2.resize(
        image_bgr,
        (max(1, int(round(w * scale))), height),
        interpolation=cv2.INTER_AREA,
    )
    return bgr_to_pil(resized)
