"""U-Net tumor segmentation, Grad-CAM ROI extraction, and MRI contrast utilities."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image
from tensorflow import keras

DEFAULT_DISPLAY_SIZE = (224, 224)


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


def segment_tumor_unet(
    seg_model: keras.Model,
    img: Image.Image,
    threshold: float = 0.5,
    display_size: tuple[int, int] = DEFAULT_DISPLAY_SIZE,
) -> tuple[Image.Image, Image.Image, float, int]:
    """Predict a pixel-level tumor mask using a trained U-Net model."""
    _, h, w, c = seg_model.input_shape
    if c == 1:
        arr = np.array(img.convert("L").resize((w, h)), dtype=np.float32)
        arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
        inp = np.expand_dims(arr, axis=(0, -1))
    else:
        arr = np.array(img.convert("RGB").resize((w, h)), dtype=np.float32)
        arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
        inp = np.expand_dims(arr, axis=0)

    pred_prob = seg_model.predict(inp, verbose=0)[0, :, :, 0]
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
