# Technical Architecture & Model Specifications

This document describes the modular architecture, preprocessing contracts, model artifacts, shared utilities, and training workflows of the **Brain Tumor MRI Detection, Classification & Segmentation** system.

---

## 1. End-to-End Inference Flow (`app/app.py`)

0. **Startup**
   - Sets `TF_ENABLE_ONEDNN_OPTS=0` before TensorFlow is imported: with TF 2.22 on some CPUs the oneDNN path made one ResNet50 prediction take ~25 s instead of under 1 s.
   - If `models/resnet50_classifier.keras` is missing, the app runs in **demo mode**: the four labeled scans in `assets/samples/` show stored results from `assets/demo/`, and a "Demo data" label appears above the finding. Demo mode ends by itself once the model files are present.
1. **Image Ingestion & Optional Contrast Enhancement**
   - Accepts `JPG`, `JPEG`, `PNG`, and `WEBP` brain MRI slices via the sidebar uploader, or one of the four sample scans in `assets/samples/`.
   - `utils/imaging.py::load_scan` opens every scan as 8-bit RGB. 16-bit and float scans are min-max scaled first; Pillow's own conversion would clip them to white.
   - Nothing runs until the user selects **Analyze scan**; that one action runs stages 1–4 in order and shows step-by-step progress. Changing a setting after an analysis re-runs it for the same scan.
   - Optionally applies **CLAHE** (`utils/segmentation.py::apply_clahe`) on the LAB luminance (`L`) channel (`clipLimit=2.0`, `tileGridSize=(8, 8)`) when enabled in the sidebar.
2. **Stage 1 — 4-Class Classification (`utils/gradcam.py::preprocess_for_classifier`)**
   - Converts the input MRI to RGB and resizes it to `224×224×3` (read from `models/classifier_meta.json`).
   - Applies `keras.applications.resnet50.preprocess_input` (ImageNet channel-wise mean subtraction in BGR order).
   - Evaluates `models/resnet50_classifier.keras` and maps the predicted index through `models/class_indices.json` (`glioma`, `meningioma`, `notumor`, `pituitary`).
3. **Stage 2 — Visual Explainability (`utils/gradcam.py`)**
   - `find_last_conv_layer` automatically locates the deepest `Conv2D` or `DepthwiseConv2D` layer (`conv5_block3_3_conv` in ResNet50).
   - `make_gradcam_heatmap` computes class-specific gradients via `tf.GradientTape`, spatially pools feature-map gradients, and normalizes the activation map to `[0, 1]`.
   - `overlay_gradcam` blends an `inferno` saliency heatmap onto the MRI using the viewer's heatmap slider (default `alpha=0.45`). A standalone `apply_gradcam` helper is also provided for batch notebook visualization.
4. **Stage 3 — Pixel-Level Tumor Segmentation (`utils/segmentation.py`)**
   - When `models/unet_segmentation.keras` is available (by default skipped when `pred_label == "notumor"` unless toggled off in the sidebar), `segment_tumor_unet` runs pixel-level segmentation:
     - Converts the MRI to `160×160×1` grayscale (`seg_model.input_shape`).
     - Applies **per-image min-max normalization** `(arr - min) / (max - min + 1e-8)` so 8-bit and higher-bit scans share an identical `[0, 1]` scale.
     - Resizes with `INTER_AREA` after normalization, the same order as in training.
     - Predicts all 8 flip/90° views and averages the aligned probability maps (`predict_tumor_probability`), resizes the result to `224×224`, and thresholds it at the sidebar slider (default from `models/segmentation_meta.json`, range `0.10–0.85`).
     - `draw_mask_overlay` renders the semi-transparent coral mask with a coral outline, extracts OpenCV external contours, and computes **Tumor area (%)** and **Regions found**.
   - If `unet_segmentation.keras` is absent, the app falls back to **Grad-CAM ROI Localization** (`extract_gradcam_roi`, default threshold `0.55`).
5. **Results Display & Report Export (`app/ui.py`)**
   - The viewer switches between **Original**, **Grad-CAM**, **Tumor outline**, and **Compare** (three captioned figures side by side).
   - The findings panel states the result as a sentence (for example "Meningioma found"), with confidence, per-class probabilities, tumor area and region count, and analysis details.
   - `report_png` composites the finding, class probabilities, the three figures, tumor area, and the research disclaimer into a downloadable PNG (`brain_mri_report_<pred_label>.png`).

---

## 2. Model Artifacts (`models/`)

| File | Role | Input Shape | Preprocessing Contract |
|---|---|---|---|
| `resnet50_classifier.keras` | Production 4-class ResNet50 classifier (**98.01%** test acc) | `(None, 224, 224, 3)` | `keras.applications.resnet50.preprocess_input` |
| `unet_segmentation.keras` | 4-level Encoder–Decoder U-Net tumor mask segmenter | `(None, 160, 160, 1)` | Per-image `[0, 1]` min-max grayscale |
| `segmentation_meta.json` | Threshold, 8-view averaging, and test scores that belong to the U-Net file | — | JSON |
| `classifier_meta.json` | Declares `architecture`, `input_size`, and `preprocess` | — | JSON |
| `class_indices.json` | Maps class names (`glioma`, `meningioma`, `notumor`, `pituitary`) to indices | — | JSON |

### Model Design Summary

The U-Net described here is the one currently in `models/`. Notebook 04 now trains its replacement: an EfficientNetV2-S encoder pretrained on ImageNet, `256×256×1` input, per-image Dice loss, and a patient-level validation split. Copy its two output files into `models/`; the app reads the input size, threshold, and averaging setting from them.

- **ResNet50 Classifier (`03_resnet50_classification_training.ipynb`):**
  - ImageNet-pretrained `ResNet50` backbone (`include_top=False`) followed by `GlobalAveragePooling2D`, `BatchNormalization`, `Dense`/`Dropout` layers, and a 4-unit `softmax` output.
  - Trained in two phases with balanced class weights: Phase 1 head warmup (`lr=1e-3`, up to 12 epochs) followed by Phase 2 fine-tuning of the top 40 layers (`lr=1e-4`, up to 20 epochs) with `EarlyStopping`, `ModelCheckpoint`, and `ReduceLROnPlateau`.
- **4-Level U-Net Segmenter (`04_unet_segmentation_training.ipynb`):**
  - Symmetric encoder–decoder (`32 → 64 → 128 → 256 → 512` bottleneck → `256 → 128 → 64 → 32`) using double `Conv2D(3×3) + BatchNormalization + ReLU` blocks, `MaxPooling2D(2)`, `UpSampling2D(2)` with skip concatenations, and a `1×1` sigmoid mask output.
  - Trained on `160×160` Figshare MRI slices and binary tumor masks using a combined `0.5 * BCE + 0.5 * (1 - Dice)` loss (`dice_bce_loss`) and monitored with Dice and IoU coefficients.

---

## 3. Shared Utilities (`utils/`)

- **`utils/gradcam.py`**
  - `preprocess_for_classifier(img, img_size=(224, 224))`
  - `find_last_conv_layer(model)`
  - `make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None)`
  - `overlay_gradcam(original_img, heatmap, alpha=0.45, img_size=(224, 224), cmap_name="inferno")`
  - `apply_gradcam(model, img_path, img_size=(224, 224), alpha=0.45)`
- **`utils/imaging.py`**
  - `to_rgb8(img)`
  - `load_scan(source)`
- **`utils/segmentation.py`**
  - `load_segmentation_meta(path)`
  - `predict_tumor_probability(seg_model, img, tta=True)`
  - `apply_clahe(img)`
  - `draw_mask_overlay(base_rgb, binary_mask, color=(255, 122, 80), contour_color=(255, 122, 80), alpha=0.22, thickness=2)`
  - `segment_tumor_unet(seg_model, img, threshold=0.25, display_size=(224, 224), tta=True)`
  - `extract_gradcam_roi(img, heatmap, threshold=0.55, display_size=(224, 224))`

- **`app/ui.py`** (app presentation layer)
  - `film`, `compare`, `steps`, `findings`, `message`
  - `report_png(input_img, gradcam_img, seg_img, seg_note, r, class_names, arch, scan_name, demo=False)`

---

## 4. Training & Evaluation Notebooks (`notebooks/`)

| Notebook | Environment | Purpose |
|---|---|---|
| `01_exploratory_data_analysis.ipynb` | Local | Class balance, image resolution distribution, and pixel intensity EDA |
| `02_data_preprocessing.ipynb` | Local | ResNet50 data augmentation, balanced class-weight computation, and `config.json` export |
| `03_resnet50_classification_training.ipynb` | Google Colab T4 / Local | Two-phase ResNet50 training, evaluation, confusion matrix, and artifact export |
| `04_unet_segmentation_training.ipynb` | Google Colab T4 / Local | U-Net training with a pretrained encoder on Figshare MRI masks, threshold choice, Dice/IoU evaluation, and export of the model with `segmentation_meta.json` |
| `05_model_evaluation_and_gradcam.ipynb` | Local | Full test-set evaluation, Grad-CAM visual verification, and U-Net sample segmentation check |

### Runtime & Theme Configuration

- **`.streamlit/config.toml`:** Configures the light theme (`#EFF4F0` background, `#12322B` text, `#0F4A3C` main action) and the green sidebar (`#0F4A3C`). The tumor outline is coral (`#FF7A50`).
- **`app/ui.py`:** Design tokens, page styles, HTML fragments for the viewer and findings panel, and the PNG report. Keep its colors in sync with `config.toml`.
- **`design/directions.html`:** The three design directions that were compared; the app uses the second one, Theatre green. `design/mockup.html` is the earlier dark design.
- **`packages.txt`:** Declares `libgl1` for headless OpenCV (`opencv-python-headless`) in Linux container deployments.
- **`run_app.bat`:** Launches Streamlit on port `8501` using `brain_tumor_env\Scripts\python.exe`.
