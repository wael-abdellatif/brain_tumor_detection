"""Scan loading shared by the app, notebooks, and tests."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps


def to_rgb8(img: Image.Image) -> Image.Image:
    """Convert any grayscale or color scan to 8-bit RGB without clipping.

    MRI exports are often 16-bit. Pillow's own convert("RGB") clips those values at 255,
    which turns the scan almost white, so high bit-depth scans are min-max scaled first.
    """
    img = ImageOps.exif_transpose(img)
    if img.mode.startswith("I") or img.mode == "F":
        arr = np.nan_to_num(np.asarray(img, dtype=np.float32))
        low, high = float(arr.min()), float(arr.max())
        arr = (arr - low) / max(high - low, 1e-8) * 255.0
        img = Image.fromarray(np.round(arr).astype(np.uint8))
    return img.convert("RGB")


def load_scan(source) -> Image.Image:
    """Open a scan from a path or file object as 8-bit RGB."""
    with Image.open(source) as img:
        return to_rgb8(img)
