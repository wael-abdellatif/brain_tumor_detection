"""Streamlit web application for Brain Tumor MRI Classification, Grad-CAM, and U-Net Segmentation."""

from __future__ import annotations

import json
import os
import sys
import time

# TensorFlow's oneDNN CPU path runs ResNet50 ~25x slower on some CPUs (seen with TF 2.22 on Windows).
# Must be set before TensorFlow is imported.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import streamlit as st
from PIL import Image, ImageFilter

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_DIR = os.path.dirname(os.path.abspath(__file__))
for p in (BASE_DIR, APP_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import ui  # noqa: E402

st.set_page_config(
    page_title="Brain MRI analysis",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(ui.CSS, unsafe_allow_html=True)

try:
    with st.spinner("Starting up. The first start can take up to a minute."):
        from tensorflow import keras
except ImportError:
    st.error("TensorFlow isn't installed. Run `pip install -r requirements.txt`, then restart the app.")
    st.stop()

from utils.gradcam import (  # noqa: E402
    find_last_conv_layer,
    make_gradcam_heatmap,
    overlay_gradcam,
    preprocess_for_classifier,
)
from utils.imaging import load_scan  # noqa: E402
from utils.segmentation import (  # noqa: E402
    apply_clahe,
    draw_mask_overlay,
    extract_gradcam_roi,
    load_segmentation_meta,
    segment_tumor_unet,
)

MODELS_DIR = os.path.join(BASE_DIR, "models")
CLASSIFIER_MODEL_PATH = os.path.join(MODELS_DIR, "resnet50_classifier.keras")
SEG_MODEL_PATH = os.path.join(MODELS_DIR, "unet_segmentation.keras")
CLASS_INDICES_PATH = os.path.join(MODELS_DIR, "class_indices.json")
META_PATH = os.path.join(MODELS_DIR, "classifier_meta.json")
SEG_META = load_segmentation_meta(os.path.join(MODELS_DIR, "segmentation_meta.json"))
SAMPLES_DIR = os.path.join(BASE_DIR, "assets", "samples")
DEMO_DIR = os.path.join(BASE_DIR, "assets", "demo")

# Labeled sample scans shipped with the repo (cropped from assets/pipeline_showcase.png).
SAMPLES = [
    ("glioma", "Coronal"),
    ("meningioma", "Axial"),
    ("pituitary", "Sagittal"),
    ("notumor", "Axial"),
]

# Sample results shown only in demo mode (no classifier file in models/).
DEMO_RESULTS = {
    "glioma": {"preds": {"glioma": 0.992, "meningioma": 0.005, "notumor": 0.001, "pituitary": 0.002}, "area": 0.49, "regions": 1},
    "meningioma": {"preds": {"glioma": 0.008, "meningioma": 0.987, "notumor": 0.002, "pituitary": 0.003}, "area": 0.66, "regions": 1},
    "pituitary": {"preds": {"glioma": 0.001, "meningioma": 0.002, "notumor": 0.001, "pituitary": 0.996}, "area": 0.40, "regions": 1},
    "notumor": {"preds": {"glioma": 0.0, "meningioma": 0.0, "notumor": 0.999, "pituitary": 0.001}, "area": None, "regions": 0},
}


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


CLASS_NAMES = load_class_names()
META = load_meta()
raw_size = META.get("input_size", [224, 224])
IMG_SIZE = (int(raw_size[0]), int(raw_size[1]))
VIEW_SIZE = (IMG_SIZE[0] * 3, IMG_SIZE[1] * 3)  # display only; models and measurements use IMG_SIZE
MODEL_ARCH = str(META.get("architecture", "ResNet50"))
HAS_CLASSIFIER = os.path.exists(CLASSIFIER_MODEL_PATH)
HAS_SEG_MODEL = os.path.exists(SEG_MODEL_PATH)
DEMO = not HAS_CLASSIFIER

ss = st.session_state
ss.setdefault("scan", None)  # {"key", "name", "plane", "sample", "image"}
ss.setdefault("result", None)


def open_sample(cls: str, plane: str) -> None:
    ss.scan = {
        "key": f"sample:{cls}",
        "name": f"{ui.label(cls)} sample",
        "plane": plane,
        "sample": cls,
        "image": Image.open(os.path.join(SAMPLES_DIR, f"{cls}.jpg")).convert("RGB"),
    }
    ss.result = None


def open_upload() -> None:
    f = ss.get("uploader")
    if f is None:
        return
    try:
        img = load_scan(f)
    except Exception:
        st.toast("That file isn't a readable image. Try a JPG, PNG, or WEBP scan.")
        return
    ss.scan = {"key": f"upload:{f.file_id}", "name": f.name, "plane": None, "sample": None, "image": img}
    ss.result = None


# ---------- Sidebar: scans and settings ----------
with st.sidebar:
    st.markdown('<div class="bt-brand">Brain MRI analysis</div>', unsafe_allow_html=True)
    st.file_uploader("Upload a scan", type=["jpg", "jpeg", "png", "webp"], key="uploader", on_change=open_upload)
    st.write("Sample scans")
    for cls, plane in SAMPLES:
        active = ss.scan is not None and ss.scan["key"] == f"sample:{cls}"
        with st.container(key=f"scan_{'on' if active else 'off'}_{cls}"):
            c_img, c_btn = st.columns([1, 4], vertical_alignment="center")
            c_img.image(os.path.join(SAMPLES_DIR, f"{cls}.jpg"), width=40)
            c_btn.button(ui.label(cls), key=f"s_{cls}", on_click=open_sample, args=(cls, plane), type="tertiary", width="stretch")

    seg_threshold = roi_threshold = None
    seg_only_on_tumor = True
    with st.expander("Analysis settings"):
        use_clahe = st.toggle("Enhance contrast (CLAHE)", value=False, help="The models were trained without it, so it can change the result.")
        if HAS_SEG_MODEL or DEMO:
            seg_threshold = st.slider("Outline threshold", 0.10, 0.85, float(SEG_META["threshold"]), 0.05, disabled=DEMO,
                                      help="Higher values keep only the pixels the U-Net is most sure about.")
            seg_only_on_tumor = st.toggle("Outline only when a tumor is found", value=True)
        else:
            roi_threshold = st.slider("Grad-CAM region threshold", 0.30, 0.85, 0.55, 0.05,
                                      help="The U-Net model wasn't found, so the tumor region is estimated from Grad-CAM.")
    if DEMO:
        st.caption("Add `resnet50_classifier.keras` and `unet_segmentation.keras` to `models/` to analyze your own scans.")
    st.caption(ui.DISCLAIMER)

params = (use_clahe, seg_threshold, roi_threshold, seg_only_on_tumor)


# ---------- Analysis ----------
def run_analysis(scan: dict, show_step) -> dict:
    """Run the full pipeline (or load demo results) and return a result dict."""
    working = apply_clahe(scan["image"]) if use_clahe else scan["image"]

    if DEMO:
        demo = DEMO_RESULTS[scan["sample"]]
        for i in range(4):
            show_step(i)
            time.sleep(0.35)
        tumor_cls = max(demo["preds"], key=demo["preds"].get)
        skip_seg = tumor_cls == "notumor" and seg_only_on_tumor
        return {
            "params": params,
            "preds": [demo["preds"][c] for c in CLASS_NAMES],
            "heatmap": None,
            "gradcam_img": Image.open(os.path.join(DEMO_DIR, f"{scan['sample']}_gradcam.jpg")).convert("RGB"),
            "seg_img": None if skip_seg else Image.open(os.path.join(DEMO_DIR, f"{scan['sample']}_seg.jpg")).convert("RGB"),
            "area": demo["area"],
            "regions": demo["regions"],
            "seg_source": "unet",
            "layer": "conv5_block3_3_conv",
            "plane": scan["plane"],
        }

    classifier = load_keras_model(CLASSIFIER_MODEL_PATH)
    seg_model = load_keras_model(SEG_MODEL_PATH) if HAS_SEG_MODEL else None
    last_conv = find_last_conv_layer(classifier)

    show_step(0)
    arr = preprocess_for_classifier(working, img_size=IMG_SIZE)
    preds = classifier.predict(arr, verbose=0)[0]
    pred_idx = int(np.argmax(preds))
    pred_label = CLASS_NAMES[pred_idx]

    show_step(1)
    heatmap = make_gradcam_heatmap(arr, classifier, last_conv, pred_idx) if last_conv else None

    show_step(2)
    seg_img, area, regions, source = None, None, 0, "unet" if seg_model is not None else "gradcam"
    if seg_model is not None:
        if not seg_only_on_tumor or pred_label != "notumor":
            mask, _, area, regions = segment_tumor_unet(seg_model, working, threshold=seg_threshold, display_size=IMG_SIZE, tta=bool(SEG_META["tta"]))
            # Redraw the same mask at display size so the outline is smooth.
            big = np.array(mask.resize(VIEW_SIZE, Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(5)))
            rgb = np.array(working.convert("RGB").resize(VIEW_SIZE, Image.Resampling.BICUBIC))
            seg_img, _, _ = draw_mask_overlay(rgb, ((big > 127) * 255).astype(np.uint8), thickness=4)
    elif heatmap is not None and pred_label != "notumor":
        _, seg_img, area, regions = extract_gradcam_roi(working, heatmap, threshold=roi_threshold, display_size=IMG_SIZE)

    show_step(3)
    return {
        "params": params,
        "preds": [float(p) for p in preds],
        "heatmap": heatmap,
        "gradcam_img": None,
        "seg_img": seg_img,
        "area": area,
        "regions": regions,
        "seg_source": source,
        "layer": last_conv,
        "plane": scan["plane"],
    }


# ---------- Main layout ----------
scan = ss.scan
col_view, col_info = st.columns([2.2, 1])
with col_view, st.container(key="stage"):
    view_slot = st.container(key="viewbar", height=64, border=False)  # kept empty before results so the scan doesn't jump
    stage = st.empty()
info_slot = col_info.container(key="findings")

if scan is None:
    stage.markdown(ui.empty_stage(), unsafe_allow_html=True)
    info_slot.markdown(ui.message("No scan open", "Results appear here after you analyze a scan.", False), unsafe_allow_html=True)
    st.stop()

can_analyze = not (DEMO and scan["sample"] is None)
result = ss.result if ss.result is not None and ss.result.get("key") == scan["key"] else None

# Settings changed after an analysis: refresh results for the same scan.
if result is not None and result["params"] != params and can_analyze:
    with info_slot, st.spinner("Updating the result with the new settings"):
        result = run_analysis(scan, lambda i: None)
    result["key"] = scan["key"]
    ss.result = result

working = apply_clahe(scan["image"]) if use_clahe else scan["image"]
base = working.convert("RGB").resize(VIEW_SIZE, Image.Resampling.BICUBIC)

if result is None:
    stage.markdown(ui.film(base, scan["name"]), unsafe_allow_html=True)
    with info_slot:
        text = f"{scan['name']} is open. One analysis finds the class, shows the model's attention, and outlines the tumor."
        st.markdown(ui.message("Ready to analyze", text, False), unsafe_allow_html=True)
        st.write("")
        if not can_analyze:
            st.info("Demo mode can only analyze the sample scans. Add the model files to `models/` to analyze your own.")
        elif st.button("Analyze scan", type="primary", width="stretch"):
            result = run_analysis(scan, lambda i: stage.markdown(ui.steps(i), unsafe_allow_html=True))
            result["key"] = scan["key"]
            ss.result = result
            st.rerun()
    st.stop()

# ---------- Results ----------
pred_label = CLASS_NAMES[int(np.argmax(result["preds"]))]
VIEWS = ["Original", "Grad-CAM", "Tumor outline", "Compare"]

with view_slot:
    v1, v2 = st.columns([2.2, 1], vertical_alignment="center")
    with v1.container(key="views"):
        view = st.segmented_control(
            "View", VIEWS, default="Tumor outline" if result["seg_img"] is not None else "Original",
            key=f"view_{scan['key']}", label_visibility="collapsed", required=True,
        )
    alpha = 0.45
    if view == "Grad-CAM":
        alpha = v2.slider("Heatmap strength", 10, 90, 45, 5, format="Heatmap %d%%", label_visibility="collapsed") / 100


def gradcam_view(a: float) -> Image.Image:
    if result["heatmap"] is not None:
        return overlay_gradcam(base, result["heatmap"], alpha=a, img_size=VIEW_SIZE)
    if result["gradcam_img"] is not None:
        return Image.blend(base, result["gradcam_img"].resize(VIEW_SIZE), min(1.0, a * 2))
    return base


seg_img = result["seg_img"].resize(VIEW_SIZE) if result["seg_img"] is not None else base
if result["seg_img"] is None:
    seg_note = "Skipped: no tumor found" if pred_label == "notumor" else "Not available"
elif result["seg_source"] == "unet":
    seg_note = "Drawn by the U-Net"
else:
    seg_note = "Approximate, from Grad-CAM"

if view == "Compare":
    stage.markdown(ui.compare(base, gradcam_view(0.45), seg_img, seg_note), unsafe_allow_html=True)
else:
    shown = {"Grad-CAM": gradcam_view(alpha), "Tumor outline": seg_img}.get(view, base)
    stage.markdown(ui.film(shown, f"{scan['name']}, {view}"), unsafe_allow_html=True)

with info_slot:
    st.markdown(ui.findings(result, CLASS_NAMES, MODEL_ARCH, use_clahe, seg_threshold, DEMO), unsafe_allow_html=True)
    st.download_button(
        "Download report",
        data=ui.report_png(base, gradcam_view(0.45), seg_img, seg_note, result, CLASS_NAMES, MODEL_ARCH, scan["name"], DEMO),
        file_name=f"brain_mri_report_{pred_label}.png",
        mime="image/png",
        type="primary",
        width="stretch",
    )
