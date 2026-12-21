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
from PIL import Image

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
from utils.segmentation import (  # noqa: E402
    apply_clahe,
    extract_gradcam_roi,
    segment_tumor_unet,
)

MODELS_DIR = os.path.join(BASE_DIR, "models")
CLASSIFIER_MODEL_PATH = os.path.join(MODELS_DIR, "resnet50_classifier.keras")
SEG_MODEL_PATH = os.path.join(MODELS_DIR, "unet_segmentation.keras")
CLASS_INDICES_PATH = os.path.join(MODELS_DIR, "class_indices.json")
META_PATH = os.path.join(MODELS_DIR, "classifier_meta.json")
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
        img = Image.open(f).convert("RGB")
    except Exception:
        st.toast("That file isn't a readable image. Try a JPG, PNG, or WEBP scan.")
        return
    ss.scan = {"key": f"upload:{f.file_id}", "name": f.name, "plane": None, "sample": None, "image": img}
    ss.result = None


# ---------- Sidebar: scans and settings ----------
with st.sidebar:
    st.markdown('<div class="bt-side-brand">Your scans</div>', unsafe_allow_html=True)
    st.file_uploader(
        "Add an MRI scan",
        type=["jpg", "jpeg", "png", "webp"],
        key="uploader",
        on_change=open_upload,
        label_visibility="collapsed",
    )
    st.markdown('<p class="bt-side-h">Sample scans</p>', unsafe_allow_html=True)
    for cls, plane in SAMPLES:
        c_img, c_btn = st.columns([1, 3], vertical_alignment="center")
        c_img.image(os.path.join(SAMPLES_DIR, f"{cls}.jpg"), width=44)
        active = ss.scan is not None and ss.scan["key"] == f"sample:{cls}"
        c_btn.button(
            f"{ui.label(cls)} · {plane.lower()}",
            key=f"s_{cls}",
            on_click=open_sample,
            args=(cls, plane),
            type="tertiary" if not active else "secondary",
            width="stretch",
        )

    st.divider()
    st.markdown('<p class="bt-side-h">Analysis settings</p>', unsafe_allow_html=True)
    use_clahe = st.toggle("Enhance contrast (CLAHE)", value=False)
    seg_threshold = roi_threshold = None
    seg_only_on_tumor = True
    if HAS_SEG_MODEL or DEMO:
        seg_threshold = st.slider("U-Net mask threshold", 0.25, 0.85, 0.50, 0.05, disabled=DEMO,
                                  help="Higher values keep only the pixels the U-Net is most sure about.")
        seg_only_on_tumor = st.toggle("Segment only when a tumor is found", value=True)
    else:
        roi_threshold = st.slider("Grad-CAM region threshold", 0.30, 0.85, 0.55, 0.05,
                                  help="U-Net model not found, so the tumor region is estimated from Grad-CAM attention.")

    st.divider()
    if DEMO:
        st.caption("Demo mode: model files aren't in `models/` yet, so sample scans show stored results. "
                   "Add `resnet50_classifier.keras` and `unet_segmentation.keras` to analyze any scan.")
    else:
        st.caption(f"{MODEL_ARCH} classifier loaded. " + ("U-Net segmentation loaded." if HAS_SEG_MODEL
                   else "U-Net not found, using Grad-CAM regions."))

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
            _, seg_img, area, regions = segment_tumor_unet(seg_model, working, threshold=seg_threshold, display_size=IMG_SIZE)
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
st.markdown(ui.top_bar(scan["name"] if scan else None, DEMO), unsafe_allow_html=True)

if DEMO and not HAS_CLASSIFIER and os.path.exists(os.path.join(MODELS_DIR, "unet_segmentation.keras")):
    st.warning("Found the U-Net model but not `resnet50_classifier.keras`. Add the classifier to leave demo mode.")

col_view, col_info = st.columns([1.6, 1], gap="large")

with col_view:
    view_slot = st.container()
    stage = st.empty()

with col_info:
    info_slot = st.container()

if scan is None:
    stage.markdown(ui.empty_viewer(), unsafe_allow_html=True)
    with info_slot:
        st.markdown(
            '<div class="bt-panel"><div class="bt-block"><p class="bt-h">Finding</p>'
            '<p class="bt-finding muted">No scan open yet.</p>'
            '<p class="bt-note">Results appear here after you analyze a scan.</p></div></div>',
            unsafe_allow_html=True,
        )
    st.stop()

can_analyze = not (DEMO and scan["sample"] is None)
result = ss.result if ss.result is not None and ss.result.get("key") == scan["key"] else None

# Settings changed after an analysis: refresh results for the same scan.
if result is not None and result["params"] != params and can_analyze:
    with st.spinner("Updating results with the new settings…"):
        result = run_analysis(scan, lambda i: None)
        result["key"] = scan["key"]
        ss.result = result

with info_slot:
    if result is None:
        st.markdown(ui.ready_panel(scan["name"]), unsafe_allow_html=True)
        if can_analyze:
            clicked = st.button("Analyze scan", type="primary", icon=":material/play_arrow:", width="stretch")
        else:
            clicked = False
            st.info("Demo mode can only analyze the sample scans. Add the model files to `models/` to analyze your own.")
    else:
        clicked = False

if clicked:
    def show_step(i: int) -> None:
        stage.markdown(ui.steps(i), unsafe_allow_html=True)

    result = run_analysis(scan, show_step)
    result["key"] = scan["key"]
    ss.result = result
    st.rerun()

working = apply_clahe(scan["image"]) if use_clahe else scan["image"]
base = working.resize(IMG_SIZE)

if result is None:
    stage.markdown(ui.viewer(base, scan["name"], scan["plane"], IMG_SIZE), unsafe_allow_html=True)
    st.stop()

# ---------- Results ----------
pred_label = CLASS_NAMES[int(np.argmax(result["preds"]))]
tumor = pred_label != "notumor"

with view_slot:
    v1, v2 = st.columns([2.2, 1], vertical_alignment="center")
    view = v1.segmented_control(
        "View",
        ["Original", "Grad-CAM", "Segmentation", "Compare"],
        default="Segmentation" if tumor else "Grad-CAM",
        key=f"view_{scan['key']}",
        label_visibility="collapsed",
    ) or "Original"
    alpha = v2.slider("Overlay strength", 0.1, 0.9, 0.45, 0.05, disabled=view in ("Original", "Compare"))


def gradcam_view(a: float) -> Image.Image:
    if result["heatmap"] is not None:
        return overlay_gradcam(working, result["heatmap"], alpha=a, img_size=IMG_SIZE)
    if result["gradcam_img"] is not None:
        return Image.blend(base, result["gradcam_img"].resize(IMG_SIZE), min(1.0, a * 2))
    return base


def seg_view(a: float) -> Image.Image | None:
    if result["seg_img"] is None:
        return None
    return Image.blend(base, result["seg_img"].convert("RGB").resize(IMG_SIZE), min(1.0, a * 2))


if not tumor and result["seg_img"] is None:
    seg_caption = "Segmentation skipped: no tumor"
elif result["seg_source"] == "unet":
    seg_caption = "U-Net tumor outline"
else:
    seg_caption = "Grad-CAM region (approximate)"

if view == "Compare":
    stage.markdown(ui.compare(base, gradcam_view(0.45), seg_view(0.45), seg_caption), unsafe_allow_html=True)
else:
    if view == "Grad-CAM":
        shown = gradcam_view(alpha)
    elif view == "Segmentation":
        shown = seg_view(alpha) or base
    else:
        shown = base
    stage.markdown(ui.viewer(shown, scan["name"], scan["plane"], IMG_SIZE), unsafe_allow_html=True)
    if view == "Segmentation" and result["seg_img"] is None:
        view_slot.caption(seg_caption + ".")

with info_slot:
    st.markdown(
        ui.findings_panel(result, CLASS_NAMES, MODEL_ARCH, use_clahe, seg_threshold),
        unsafe_allow_html=True,
    )
    report = ui.report_png(base, gradcam_view(0.45), seg_view(0.45), seg_caption, result, CLASS_NAMES, MODEL_ARCH, scan["name"])
    st.write("")
    st.download_button(
        "Download report",
        data=report,
        file_name=f"brain_mri_report_{pred_label}.png",
        mime="image/png",
        type="primary",
        icon=":material/download:",
        width="stretch",
    )
    st.markdown(f'<p class="bt-disc">{ui.DISCLAIMER}</p>', unsafe_allow_html=True)
