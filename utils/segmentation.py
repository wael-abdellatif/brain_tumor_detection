"""U-Net tumor segmentation, Grad-CAM ROI extraction, and MRI contrast utilities."""

from __future__ import annotations

import json
import os

import cv2
import numpy as np
from PIL import Image
from tensorflow import keras

DEFAULT_DISPLAY_SIZE = (224, 224)
DEFAULT_THRESHOLD = 0.25  # tuned for the 8-view average; see models/segmentation_meta.json


def load_segmentation_meta(path: str) -> dict:
    """Read the settings that belong to the U-Net file, with defaults if the file is missing."""
    meta = {"architecture": "U-Net", "threshold": DEFAULT_THRESHOLD, "tta": True}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            meta.update(json.load(f))
    return meta


def apply_clahe(img: Image.Image) -> Image.Image:
    """Enhance local MRI contrast using CLAHE on the LAB luminance channel."""
    rgb = np.array(img.convert("RGB"))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l_ch)
    merged = cv2.cvtColor(cv2.merge((enhanced_l, a_ch, b_ch)), cv2.COLOR_LAB2RGB)
    return Image.fromarray(merged)


def draw_mask_overlay(
    base_rgb: np.ndarray,
    binary_mask: np.ndarray,
    color: tuple[int, int, int] = (255, 122, 80),
    contour_color: tuple[int, int, int] = (255, 122, 80),
    alpha: float = 0.22,
    thickness: int = 2,
) -> tuple[Image.Image, float, int]:
    """Overlay a binary tumor mask and contour outlines onto an RGB image."""
    overlay = base_rgb.copy()
    mask_bool = binary_mask > 0
    if np.any(mask_bool):
        colored = np.zeros_like(base_rgb)
        colored[mask_bool] = color
        overlay = cv2.addWeighted(overlay, 1.0, colored, alpha, 0)
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, contour_color, thickness)
    else:
        contours = []
    area_pct = float(np.mean(mask_bool) * 100.0)
    return Image.fromarray(overlay), area_pct, len(contours)


def predict_tumor_probability(seg_model: keras.Model, img: Image.Image, tta: bool = True) -> np.ndarray:
    """Return the U-Net tumor probability map at the model's input size.

    With tta=True the scan is predicted in all 8 flip/90-degree orientations (the same ones used
    as training augmentation) and the aligned maps are averaged.
    """
    _, h, w, c = seg_model.input_shape
    # Same order as training: normalize at full resolution, then area-resize.
    arr = np.array(img.convert("L" if c == 1 else "RGB"), dtype=np.float32)
    arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
    arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_AREA).reshape(h, w, c)

    if not tta or h != w:
        return seg_model.predict(arr[np.newaxis], verbose=0)[0, :, :, 0]

    views = [np.rot90(a, k) for a in (arr, arr[:, ::-1]) for k in range(4)]
    probs = seg_model.predict(np.stack(views), verbose=0)[..., 0]
    aligned = [np.rot90(p, -(i % 4)) for i, p in enumerate(probs)]
    aligned = [p if i < 4 else p[:, ::-1] for i, p in enumerate(aligned)]
    return np.mean(aligned, axis=0).astype(np.float32)


def segment_tumor_unet(
    seg_model: keras.Model,
    img: Image.Image,
    threshold: float = DEFAULT_THRESHOLD,
    display_size: tuple[int, int] = DEFAULT_DISPLAY_SIZE,
    tta: bool = True,
) -> tuple[Image.Image, Image.Image, float, int]:
    """Predict a pixel-level tumor mask using a trained U-Net model."""
    pred_prob = predict_tumor_probability(seg_model, img, tta=tta)
    prob_resized = cv2.resize(pred_prob, display_size, interpolation=cv2.INTER_LINEAR)
    binary_mask = (prob_resized >= threshold).astype(np.uint8) * 255

    base_rgb = np.array(img.convert("RGB").resize(display_size))
    overlay_img, area_pct, regions = draw_mask_overlay(base_rgb, binary_mask)
    return Image.fromarray(binary_mask), overlay_img, area_pct, regions


def extract_gradcam_roi(
    img: Image.Image,
    heatmap: np.ndarray,
    threshold: float = 0.55,
    display_size: tuple[int, int] = DEFAULT_DISPLAY_SIZE,
) -> tuple[Image.Image, Image.Image, float, int]:
    """Fallback approximate ROI mask and bounding box from a Grad-CAM heatmap."""
    base_rgb = np.array(img.convert("RGB").resize(display_size))
    heatmap_resized = cv2.resize(heatmap, display_size, interpolation=cv2.INTER_LINEAR)
    binary_mask = (heatmap_resized >= threshold).astype(np.uint8) * 255
    overlay_img, area_pct, regions = draw_mask_overlay(
        base_rgb, binary_mask, color=(255, 122, 80), alpha=0.22
    )

    overlay_np = np.array(overlay_img)
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        x, y, bw, bh = cv2.boundingRect(largest)
        cv2.rectangle(overlay_np, (x, y), (x + bw, y + bh), (255, 122, 80), 2)
    return Image.fromarray(binary_mask), Image.fromarray(overlay_np), area_pct, regions
