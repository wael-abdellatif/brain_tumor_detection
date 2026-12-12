"""Streamlit web application for Brain Tumor MRI Classification, Grad-CAM, and U-Net Segmentation."""

from __future__ import annotations

import io
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

try:
    from tensorflow import keras
except ImportError:
    st.error("TensorFlow is not installed. Please run `pip install -r requirements.txt`.")
    st.stop()

from utils.gradcam import (  # noqa: E402
    find_last_conv_layer,
    make_gradcam_heatmap,
    overlay_gradcam,
    preprocess_for_classifier,
)
from utils.segmentation import (  # noqa: E402
    apply_clahe,
    extract_gradcam_roi,
    segment_tumor_unet,
)

st.set_page_config(
    page_title="Brain Tumor MRI · Classifier, Grad-CAM & U-Net",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');
  html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; color: #e8e8f0; }
  section[data-testid="stSidebar"] { background: #0f0f1a; border-right: 1px solid #1e1e2e; }
  section[data-testid="stSidebar"] * { color: #e8e8f0; }
  h1, h2, h3 { font-family: 'IBM Plex Mono', monospace; letter-spacing: -0.02em; }
  h1 { color: #00e5ff; font-size: 2rem; }
  h2 { color: #b0b8d8; font-size: 1.05rem; font-weight: 400; }
  h3 { color: #00e5ff; font-size: 0.95rem; }
  div[data-testid="metric-container"] { background: #12121f; border: 1px solid #1e1e35; border-radius: 8px; padding: 1rem; }
  div[data-testid="metric-container"] label { font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; color: #8a99c8 !important; text-transform: uppercase; letter-spacing: 0.08em; }
  div[data-testid="metric-container"] [data-testid="stMetricValue"] { font-family: 'IBM Plex Mono', monospace; color: #00e5ff !important; font-size: 1.7rem; }
  [data-testid="stFileUploaderDropzone"] { background: #12121f !important; border: 1px dashed #2e3b5e !important; border-radius: 8px !important; color: #e8e8f0 !important; }
  [data-testid="stFileUploaderDropzone"] * { color: #d0d7ee !important; }
  [data-testid="stFileUploaderDropzone"] button { color: #0a0a0f !important; background: #00e5ff !important; border: none !important; font-weight: 600 !important; }
  .conf-bar-wrap { background: #12121f; border-radius: 4px; overflow: hidden; height: 8px; margin-top: 4px; }
  .conf-bar-fill { height: 8px; border-radius: 4px; background: linear-gradient(90deg, #0061ff, #00e5ff); }
  .pred-badge { display: inline-block; background: rgba(0,229,255,0.12); border: 1px solid #00e5ff44; color: #00e5ff; font-family: 'IBM Plex Mono', monospace; font-size: 0.85rem; padding: 2px 10px; border-radius: 20px; margin-top: 6px; }
</style>
""",
    unsafe_allow_html=True,
)

MODELS_DIR = os.path.join(BASE_DIR, "models")
CLASSIFIER_MODEL_PATH = os.path.join(MODELS_DIR, "resnet50_classifier.keras")
SEG_MODEL_PATH = os.path.join(MODELS_DIR, "unet_segmentation.keras")
CLASS_INDICES_PATH = os.path.join(MODELS_DIR, "class_indices.json")
META_PATH = os.path.join(MODELS_DIR, "classifier_meta.json")


def load_class_names() -> list[str]:
    """Load ordered class labels from models/class_indices.json."""
    if os.path.exists(CLASS_INDICES_PATH):
        try:
            with open(CLASS_INDICES_PATH, "r", encoding="utf-8") as f:
                idx_map = json.load(f)
            return [name for name, _ in sorted(idx_map.items(), key=lambda kv: kv[1])]
        except Exception:
            pass
    return ["glioma", "meningioma", "notumor", "pituitary"]


def load_meta() -> dict:
    """Load classifier metadata from models/classifier_meta.json."""
    if os.path.exists(META_PATH):
        try:
            with open(META_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


@st.cache_resource
def load_keras_model(model_path: str):
    """Load a serialized Keras model for inference."""
    if not os.path.exists(model_path):
        return None
    return keras.models.load_model(model_path, compile=False)


def build_diagnostic_report_png(
    original_img: Image.Image,
    gradcam_img: Image.Image | None,
    seg_overlay_img: Image.Image | None,
    seg_title: str,
    pred_label: str,
    confidence: float,
    class_names: list[str],
    preds: np.ndarray,
    model_used: str,
) -> bytes:
    """Render a downloadable PNG summary report with MRI, Grad-CAM, and Segmentation."""
    fig = plt.figure(figsize=(12, 6.2), facecolor="#0a0a0f")
    gs = fig.add_gridspec(2, 3, height_ratios=[0.28, 1.0], hspace=0.28, wspace=0.18)

    ax_hdr = fig.add_subplot(gs[0, :])
    ax_hdr.set_facecolor("#0f0f1a")
    ax_hdr.axis("off")
    ax_hdr.text(0.01, 0.72, "BRAIN TUMOR MRI ANALYSIS REPORT", color="#00e5ff", fontsize=15, fontweight="bold", family="monospace")
    probs_line = " | ".join(f"{c}: {p * 100:.1f}%" for c, p in zip(class_names, preds))
    ax_hdr.text(0.01, 0.35, f"Prediction: {pred_label.upper()} ({confidence * 100:.1f}%)   •   Model: {model_used}", color="#e8e8f0", fontsize=11, fontweight="bold")
    ax_hdr.text(0.01, 0.05, f"Probabilities: {probs_line}", color="#9fb0dc", fontsize=9.5)

    panels = [
        ("Original MRI", original_img.convert("RGB").resize(IMG_SIZE)),
        ("Grad-CAM Saliency", gradcam_img if gradcam_img is not None else original_img.convert("RGB").resize(IMG_SIZE)),
        (seg_title, seg_overlay_img if seg_overlay_img is not None else original_img.convert("RGB").resize(IMG_SIZE)),
    ]
    for idx, (title, panel_img) in enumerate(panels):
        ax = fig.add_subplot(gs[1, idx])
        ax.imshow(panel_img)
        ax.set_title(title, color="#00e5ff", fontsize=11, pad=8)
        ax.axis("off")

    fig.text(
        0.5,
        0.015,
        "Disclaimer: For academic & research assistance only — not a substitute for clinical diagnosis.",
        ha="center",
        color="#8a99c8",
        fontsize=8.5,
    )

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()


CLASS_NAMES = load_class_names()
META = load_meta()
raw_size = META.get("input_size", [224, 224])
IMG_SIZE = (int(raw_size[0]), int(raw_size[1]))
MODEL_ARCH = str(META.get("architecture", "ResNet50"))
HAS_SEG_MODEL = os.path.exists(SEG_MODEL_PATH)

with st.sidebar:
    st.markdown("## 🧠 Brain Tumor MRI")
    st.markdown("---")

    if not os.path.exists(CLASSIFIER_MODEL_PATH):
        st.error(f"Classifier model not found at `{CLASSIFIER_MODEL_PATH}`")
        st.stop()

    st.markdown("**Pipeline Models**")
    st.success(f"{MODEL_ARCH} Classifier (`resnet50_classifier.keras`)")

    use_clahe = st.checkbox("Enhance contrast (CLAHE)", value=False)

    st.markdown("---")
    st.markdown("**Segmentation / Localization**")
    if HAS_SEG_MODEL:
        st.success("U-Net loaded (`unet_segmentation.keras`)")
        seg_threshold = st.slider("U-Net mask threshold", 0.25, 0.85, 0.50, 0.05)
        seg_only_on_tumor = st.checkbox("Segment only if tumor detected", value=True)
    else:
        st.info("U-Net model not found — using Grad-CAM ROI localization.")
        roi_threshold = st.slider("Grad-CAM ROI threshold", 0.30, 0.85, 0.55, 0.05)

    st.markdown("---")
    st.markdown("**Grad-CAM Display**")
    alpha_slider = st.slider("Overlay strength", 0.1, 0.9, 0.45, 0.05)
    show_raw_heatmap = st.checkbox("Show raw heatmap", value=False)

    st.markdown("---")
    st.markdown("**Classes**")
    for c in CLASS_NAMES:
        st.markdown(f"- `{c}`")

st.markdown("# 🧠 Brain Tumor Classifier · Grad-CAM & Segmentation")
st.markdown("## Upload an MRI scan — get classification, Grad-CAM explainability, and U-Net tumor segmentation")
st.markdown("---")

classifier_model = load_keras_model(CLASSIFIER_MODEL_PATH)
if classifier_model is None:
    st.error("Failed to load the classification model.")
    st.stop()

seg_model = load_keras_model(SEG_MODEL_PATH) if HAS_SEG_MODEL else None
last_conv = find_last_conv_layer(classifier_model)

uploaded = st.file_uploader("Drop an MRI image here (JPG / PNG / WEBP)", type=["jpg", "jpeg", "png", "webp"])

if uploaded is None:
    st.info("👆 Upload a brain MRI image to get started (sample images are available in `test_samples/`).")
    st.stop()

original_img = Image.open(uploaded)
working_img = apply_clahe(original_img) if use_clahe else original_img

with st.spinner("Running classification, Grad-CAM & segmentation…"):
    img_array = preprocess_for_classifier(working_img, img_size=IMG_SIZE)
    preds = classifier_model.predict(img_array, verbose=0)[0]
    pred_idx = int(np.argmax(preds))
    confidence = float(preds[pred_idx])
    pred_label = CLASS_NAMES[pred_idx]

    heatmap = make_gradcam_heatmap(img_array, classifier_model, last_conv, pred_idx) if last_conv else None
    gradcam_img = overlay_gradcam(working_img, heatmap, alpha=alpha_slider, img_size=IMG_SIZE) if heatmap is not None else None

    seg_mask_img, seg_overlay_img, area_pct, regions = None, None, 0.0, 0
    using_unet = False
    if seg_model is not None:
        if not seg_only_on_tumor or pred_label != "notumor":
            seg_mask_img, seg_overlay_img, area_pct, regions = segment_tumor_unet(
                seg_model, working_img, threshold=seg_threshold, display_size=IMG_SIZE
            )
            using_unet = True
    elif heatmap is not None and pred_label != "notumor":
        seg_mask_img, seg_overlay_img, area_pct, regions = extract_gradcam_roi(
            working_img, heatmap, threshold=roi_threshold, display_size=IMG_SIZE
        )

col_img, col_info = st.columns([1.05, 1], gap="large")

with col_img:
    st.markdown("### Input MRI" + (" (CLAHE Enhanced)" if use_clahe else ""))
    st.image(working_img, width="stretch")

with col_info:
    st.markdown("### Prediction")
    m1, m2 = st.columns(2)
    m1.metric("Prediction", pred_label.upper())
    m2.metric("Confidence", f"{confidence * 100:.1f}%")
    bar_pct = int(confidence * 100)
    st.markdown(
        f'<div class="conf-bar-wrap"><div class="conf-bar-fill" style="width:{bar_pct}%"></div></div>'
        f'<div class="pred-badge">{pred_label} · {MODEL_ARCH}</div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown("### All class probabilities")
    fig, ax = plt.subplots(figsize=(5, 2.8))
    fig.patch.set_facecolor("#0a0a0f")
    ax.set_facecolor("#12121f")
    colors = ["#00e5ff" if i == pred_idx else "#2a3a5a" for i in range(len(CLASS_NAMES))]
    ax.barh(CLASS_NAMES, preds * 100, color=colors, height=0.55)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Confidence (%)", color="#8a99c8", fontsize=8)
    ax.tick_params(colors="#d0d7ee", labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#1e1e35")
    plt.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)

st.markdown("---")
st.markdown("### 🔥 Explainability & Tumor Localization")

tab_gradcam, tab_seg = st.tabs(["🔥 Grad-CAM Saliency", "🎯 Tumor Segmentation / ROI"])

with tab_gradcam:
    if gradcam_img is None:
        st.warning("Could not generate Grad-CAM — no Conv2D layer found in model.")
    else:
        gcol1, gcol2 = st.columns(2, gap="medium")
        with gcol1:
            st.markdown("**Overlay** — model attention on input")
            st.image(gradcam_img, width="stretch")
        with gcol2:
            if show_raw_heatmap:
                st.markdown("**Raw heatmap**")
                fig2, ax2 = plt.subplots(figsize=(4, 4))
                fig2.patch.set_facecolor("#0a0a0f")
                im = ax2.imshow(heatmap, cmap="inferno", interpolation="bilinear")
                plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
                ax2.axis("off")
                plt.tight_layout()
                st.pyplot(fig2, width="stretch")
                plt.close(fig2)
            else:
                st.markdown("**Side-by-side**")
                fig3, axes = plt.subplots(1, 2, figsize=(7, 3.5))
                fig3.patch.set_facecolor("#0a0a0f")
                for ax in axes:
                    ax.set_facecolor("#0a0a0f")
                    ax.axis("off")
                axes[0].imshow(working_img.convert("RGB").resize(IMG_SIZE))
                axes[0].set_title("Input", color="#b0b8d8", fontsize=9)
                axes[1].imshow(gradcam_img)
                axes[1].set_title("Grad-CAM", color="#00e5ff", fontsize=9)
                plt.tight_layout()
                st.pyplot(fig3, width="stretch")
                plt.close(fig3)
        if last_conv:
            st.caption(f"Grad-CAM target layer: `{last_conv}`")

with tab_seg:
    if pred_label == "notumor" and (not HAS_SEG_MODEL or seg_only_on_tumor):
        st.success("No tumor detected (`notumor`) — segmentation overlay skipped.")
    elif seg_overlay_img is not None:
        s1, s2, s3 = st.columns([1, 1, 0.85], gap="medium")
        with s1:
            st.markdown("**Binary Mask**")
            st.image(seg_mask_img, width="stretch")
        with s2:
            st.markdown("**U-Net Segmentation Overlay**" if using_unet else "**Grad-CAM Attention ROI (Approx.)**")
            st.image(seg_overlay_img, width="stretch")
        with s3:
            st.metric("Highlighted Area", f"{area_pct:.2f}%")
            st.metric("Detected Regions", str(regions))
            if using_unet:
                st.caption("Pixel-level segmentation produced by U-Net (`unet_segmentation.keras`).")
            else:
                st.caption("Approximate region extracted from Grad-CAM attention.")
    else:
        st.info("Localization could not be generated for this image.")

report_title = "U-Net Segmentation" if using_unet else "Grad-CAM ROI"
report_bytes = build_diagnostic_report_png(
    original_img=working_img,
    gradcam_img=gradcam_img,
    seg_overlay_img=seg_overlay_img,
    seg_title=report_title,
    pred_label=pred_label,
    confidence=confidence,
    class_names=CLASS_NAMES,
    preds=preds,
    model_used=MODEL_ARCH,
)

st.markdown("---")
dl_col, exp_col = st.columns([1, 2])
with dl_col:
    st.download_button(
        label="📄 Download Diagnostic Report (PNG)",
        data=report_bytes,
        file_name=f"brain_mri_report_{pred_label}.png",
        mime="image/png",
        width="stretch",
    )
with exp_col:
    with st.expander("📊 Full probability breakdown"):
        df = pd.DataFrame({"Class": CLASS_NAMES, "Score": [f"{p * 100:.2f}%" for p in preds]})
        st.dataframe(df, width="stretch", hide_index=True)

st.caption("⚠️ Medical Disclaimer: This tool is intended for academic and research purposes only and is not a substitute for professional medical diagnosis.")
