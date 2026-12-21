"""Grad-CAM explainability and ResNet50 classifier preprocessing utilities."""

from __future__ import annotations

import cv2
import matplotlib
import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow import keras

DEFAULT_IMG_SIZE = (224, 224)


def preprocess_for_classifier(
    img: Image.Image,
    img_size: tuple[int, int] = DEFAULT_IMG_SIZE,
) -> np.ndarray:
    """Resize an RGB image and apply ResNet50 ImageNet preprocessing."""
    resized = img.convert("RGB").resize(img_size)
    arr = np.array(resized, dtype=np.float32)
    arr = keras.applications.resnet50.preprocess_input(arr)
    return np.expand_dims(arr, axis=0)


def find_last_conv_layer(model: keras.Model) -> str | None:
    """Return the name of the deepest Conv2D or DepthwiseConv2D layer."""
    for layer in reversed(model.layers):
        if isinstance(layer, (keras.layers.Conv2D, keras.layers.DepthwiseConv2D)):
            return layer.name
        if hasattr(layer, "layers"):
            for sub in reversed(layer.layers):
                if isinstance(sub, (keras.layers.Conv2D, keras.layers.DepthwiseConv2D)):
                    return sub.name
    return None


def make_gradcam_heatmap(
    img_array: np.ndarray,
    model: keras.Model,
    last_conv_layer_name: str,
    pred_index: int | None = None,
) -> np.ndarray | None:
    """Compute a normalized [0, 1] Grad-CAM saliency map for the predicted class."""
    try:
        grad_model = keras.models.Model(
            inputs=model.inputs,
            outputs=[model.get_layer(last_conv_layer_name).output, model.output],
        )
    except ValueError:
        return None

    with tf.GradientTape() as tape:
        inputs = tf.cast(img_array, tf.float32)
        conv_outputs, predictions = grad_model(inputs)
        if pred_index is None:
            pred_index = int(tf.argmax(predictions[0]))
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    if grads is None:
        return None

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = conv_outputs[0] @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0).numpy()
    # Very confident predictions have gradients near 1e-8, so a fixed epsilon here would fade the map.
    peak = float(heatmap.max())
    return heatmap / peak if peak > 0 else heatmap


def overlay_gradcam(
    original_img: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    img_size: tuple[int, int] = DEFAULT_IMG_SIZE,
    cmap_name: str = "inferno",
) -> Image.Image:
    """Blend a Grad-CAM heatmap onto the resized RGB MRI image."""
    img = np.array(original_img.convert("RGB").resize(img_size))
    heatmap_resized = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    colormap = matplotlib.colormaps.get_cmap(cmap_name)
    heatmap_color = np.uint8(255 * colormap(heatmap_resized)[:, :, :3])
    superimposed = cv2.addWeighted(img, 1 - alpha, heatmap_color, alpha, 0)
    return Image.fromarray(superimposed)


def apply_gradcam(
    model: keras.Model,
    img_path: str,
    img_size: tuple[int, int] = DEFAULT_IMG_SIZE,
    alpha: float = 0.45,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate original image, colored Grad-CAM heatmap, and blended overlay arrays."""
    original_img = Image.open(img_path).convert("RGB").resize(img_size)
    img_array = preprocess_for_classifier(original_img, img_size=img_size)
    last_conv = find_last_conv_layer(model)
    if last_conv is None:
        raise ValueError("No Conv2D layer found in model for Grad-CAM.")

    heatmap = make_gradcam_heatmap(img_array, model, last_conv)
    if heatmap is None:
        raise RuntimeError("Failed to generate Grad-CAM heatmap.")

    heatmap_resized = cv2.resize(heatmap, img_size)
    colormap = matplotlib.colormaps.get_cmap("jet")
    heatmap_colored = np.uint8(255 * colormap(heatmap_resized)[:, :, :3])
    superimposed = np.array(overlay_gradcam(original_img, heatmap, alpha=alpha, img_size=img_size, cmap_name="jet"))
    return np.array(original_img), heatmap_colored, superimposed
