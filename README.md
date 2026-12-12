# Brain Tumor MRI Detection, Classification & Segmentation

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Accuracy](https://img.shields.io/badge/Test_Accuracy-98.01%25-00E5FF?style=for-the-badge)
![Segmentation](https://img.shields.io/badge/Segmentation-4--Level_U--Net-7EE787?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Research_Prototype-orange?style=for-the-badge)

An end-to-end medical imaging system for **automated brain tumor classification, visual explainability (Grad-CAM), and pixel-level tumor segmentation (U-Net)** from T1-weighted MRI slices, served through an interactive **Streamlit** application.

The project is designed as a complete, reproducible reference implementation: from data exploration and training notebooks to a production-style inference app with downloadable diagnostic reports.

---

## Table of Contents

- [Overview](#overview)
- [At a Glance](#at-a-glance)
- [System Architecture](#system-architecture)
- [Repository Structure](#repository-structure)
- [Prerequisites](#prerequisites)
- [Quick Start](#quick-start)
- [Model Artifacts](#model-artifacts)
- [Using the Application](#using-the-application)
- [Training Your Own Models](#training-your-own-models)
- [Benchmark Results](#benchmark-results)
- [Datasets](#datasets)
- [Troubleshooting](#troubleshooting)
- [Deployment Notes](#deployment-notes)
- [Contributing](#contributing)
- [License & Disclaimer](#license--disclaimer)
- [Author](#author)

---

## Overview

Brain tumor diagnosis from MRI requires both **accurate classification** and **spatial localization** of the lesion. This project addresses both:

| Stage | What it does | Model |
|---|---|---|
| 1. Classification | Assigns one of four labels: `glioma`, `meningioma`, `notumor`, `pituitary` | ResNet50 (transfer learning) |
| 2. Explainability | Highlights the image regions driving the prediction | Grad-CAM on `conv5_block3_3_conv` |
| 3. Segmentation | Produces a pixel-level tumor mask, area %, and region count | 4-level U-Net |
| 4. Reporting | Exports a one-click PNG diagnostic summary | Streamlit + Matplotlib |

The application is **metadata-driven**: input size, class order, and model architecture are read from `models/*.json`, so retrained artifacts can be dropped in without code changes.

### Visual Pipeline Showcase

![Brain Tumor MRI Pipeline Showcase](assets/pipeline_showcase.png)

---

## At a Glance

| Item | Details |
|---|---|
| **Task** | 4-class MRI classification + Grad-CAM + binary tumor segmentation |
| **Test accuracy** | **98.01%** (weighted F1: 98.00%) on 1,405 held-out scans |
| **Classifier input** | `224 × 224 × 3`, `resnet50.preprocess_input` |
| **Segmenter input** | `160 × 160 × 1` grayscale, per-image min-max normalization |
| **Interface** | Streamlit (single-page, dark theme) |
| **Supported uploads** | JPG, JPEG, PNG, WEBP |
| **Hardware for inference** | CPU is sufficient; GPU optional |
| **Python** | 3.10+ (3.10–3.12 recommended) |

---

## System Architecture

```mermaid
flowchart LR
    A["Input MRI<br/>(JPG / PNG / WEBP)"] --> B["Optional CLAHE<br/>Contrast Enhancement"]
    B --> C["ResNet50 Classifier<br/>224x224 RGB"]
    C --> D["4-Class Prediction<br/>+ Confidence"]
    C --> E["Grad-CAM<br/>Saliency Map"]
    D -->|"Tumor Detected"| F["U-Net Segmentation<br/>160x160 Grayscale"]
    F --> G["Binary Mask<br/>Contours, Area %, Regions"]
    E --> H["Downloadable PNG<br/>Diagnostic Report"]
    D --> H
    G --> H
```

**Inference contract**

1. The uploaded image is converted to RGB and resized to the classifier input size declared in `models/classifier_meta.json`.
2. Pixels are normalized with `keras.applications.resnet50.preprocess_input`.
3. The predicted index is mapped to a class through `models/class_indices.json`.
4. Grad-CAM gradients are computed for the predicted class only.
5. If U-Net weights are present and a tumor is detected, segmentation runs; otherwise the app falls back to an approximate **Grad-CAM attention ROI**.

For a deeper technical breakdown, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Repository Structure

```text
brain_tumor_detection/
├── .streamlit/
│   └── config.toml                     # Dark theme configuration
├── app/
│   └── app.py                          # Streamlit application (inference + report export)
├── assets/
│   └── pipeline_showcase.png           # README pipeline visual
├── docs/
│   └── ARCHITECTURE.md                 # Technical architecture and model specifications
├── models/
│   ├── class_indices.json              # Class-name to index mapping
│   ├── classifier_meta.json            # Architecture, input size, preprocessing contract
│   ├── resnet50_classifier.keras       # NOT in Git — trained artifacts (see below)
│   └── unet_segmentation.keras         # NOT in Git — optional trained artifacts
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_resnet50_classification_training.ipynb
│   ├── 04_unet_segmentation_training.ipynb
│   ├── 05_model_evaluation_and_gradcam.ipynb
│   └── config.json                     # Saved preprocessing and class-weight configuration
├── utils/
│   ├── __init__.py
│   ├── gradcam.py                      # Preprocessing, Grad-CAM, overlay utilities
│   └── segmentation.py                 # CLAHE, U-Net inference, mask overlays, ROI fallback
├── packages.txt                        # System packages for Linux deployments (libgl1)
├── requirements.txt                    # Python dependencies
├── run_app.bat                         # One-click Windows launcher
├── .gitignore
└── README.md
```

> **Note:** `dataset/`, `test_samples/`, `brain_tumor_env/`, and the trained `.keras` weights are intentionally excluded from Git (large files / local-only assets).

---

## Prerequisites

Before you begin, make sure you have:

- **Git** installed — [git-scm.com/downloads](https://git-scm.com/downloads)
- **Python 3.10–3.12 (64-bit)** — [python.org/downloads](https://www.python.org/downloads/)
  - On Windows, enable **"Add Python to PATH"** during installation.
- **8 GB RAM or more** (16 GB recommended if you also train models)
- **~2 GB free disk space** for dependencies and model artifacts
- A terminal:
  - Windows: PowerShell (recommended) or Command Prompt
  - macOS / Linux: any shell

> A GPU is **not required** to run the app. Training the notebooks is significantly faster on a CUDA GPU or Google Colab T4.

Verify your setup:

```bash
git --version
python --version
```

---

## Quick Start

The fastest path from zero to a running application is five steps.

### Step 1 — Clone the repository

```bash
git clone https://github.com/wael-abdellatif/brain_tumor_detection.git
cd brain_tumor_detection
```

### Step 2 — Create a virtual environment

**Windows (PowerShell)**

```powershell
py -3.11 -m venv brain_tumor_env
.\brain_tumor_env\Scripts\Activate.ps1
```

If PowerShell blocks script execution, allow it for this session only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

**macOS / Linux**

```bash
python3 -m venv brain_tumor_env
source brain_tumor_env/bin/activate
```

> The name `brain_tumor_env` is not mandatory, but `run_app.bat` expects it. If you choose a different name, launch the app manually (Step 5).

### Step 3 — Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

This installs TensorFlow, Streamlit, OpenCV (headless), NumPy, pandas, matplotlib, scikit-learn, and the notebook tooling.

### Step 4 — Provide the trained model artifacts

The repository contains **metadata only**. The trained weights exceed GitHub's 100 MB file limit and must be obtained separately.

**Required to launch the app:**

```text
models/resnet50_classifier.keras
```

**Optional (enables pixel-level segmentation):**

```text
models/unet_segmentation.keras
```

Choose one of the following:

- **You already have the artifacts** (e.g., received them from the author): copy both files into `models/`.
- **You are starting from scratch:** train them using [`notebooks/03_resnet50_classification_training.ipynb`](notebooks/03_resnet50_classification_training.ipynb) and [`notebooks/04_unet_segmentation_training.ipynb`](notebooks/04_unet_segmentation_training.ipynb) — see [Training Your Own Models](#training-your-own-models).

If the classifier is missing, the app stops with a clear error. If only the U-Net is missing, the app still runs and falls back to Grad-CAM ROI localization.

### Step 5 — Launch the application

```bash
python -m streamlit run app/app.py
```

On Windows, you can also double-click [`run_app.bat`](run_app.bat) (requires the `brain_tumor_env` folder).

Open **http://localhost:8501** in your browser. The first launch may take 30–90 seconds while TensorFlow loads and the models warm up.

To stop the server, press `Ctrl + C` in the terminal.

---

## Model Artifacts

| File | Role | Mandatory | Input | Preprocessing |
|---|---|---|:---:|---|
| `models/resnet50_classifier.keras` | 4-class ResNet50 classifier | ✅ | `224 × 224 × 3` | `keras.applications.resnet50.preprocess_input` |
| `models/unet_segmentation.keras` | 4-level U-Net tumor segmenter | ❌ | `160 × 160 × 1` | Per-image min-max scaling to `[0, 1]` |
| `models/class_indices.json` | Maps class names to output indices | ✅ | — | — |
| `models/classifier_meta.json` | Declares architecture, input size, preprocessing | ✅ | — | — |

### Why are the weights not in the repository?

GitHub rejects individual files larger than **100 MB** (and warns above 50 MB). The classifier is approximately **219 MB** and the U-Net approximately **91 MB**. Committing them directly would break cloning for everyone.

Recommended distribution options:

1. **GitHub Releases** — attach the `.keras` files as release assets and document the download link here.
2. **Git LFS** — track `models/*.keras` with Git LFS (requires LFS bandwidth for users).
3. **External storage** — Google Drive, Hugging Face Hub, or an internal artifact registry.

If you retrain the models, keep the filenames and the two JSON metadata files consistent with the new artifacts.

---

## Using the Application

### Step-by-step walkthrough

1. **Start the server** and open `http://localhost:8501`.
2. **Upload an MRI slice** using the file uploader (JPG, JPEG, PNG, or WEBP).
3. **Review the prediction panel** — predicted class, confidence, and the full probability distribution across all four classes.
4. **Inspect Grad-CAM** — the *Grad-CAM Saliency* tab shows the model's attention map over the MRI. Enable *Show raw heatmap* in the sidebar to see the unblended activation map.
5. **Inspect localization** — the *Tumor Segmentation / ROI* tab shows the binary mask, the overlay, the highlighted area percentage, and the number of detected regions. With U-Net weights present, this is pixel-level segmentation; without them, it is an approximate Grad-CAM ROI.
6. **Download the report** — click **Download Diagnostic Report (PNG)** to get a summary containing the original MRI, Grad-CAM, segmentation/ROI, probabilities, and a research disclaimer.

### Sidebar controls

| Control | Default | Purpose |
|---|---:|---|
| **Enhance contrast (CLAHE)** | Off | Applies contrast-limited adaptive histogram equalization on the LAB luminance channel before inference |
| **U-Net mask threshold** | `0.50` (range `0.25–0.85`) | Probability cutoff for the binary tumor mask; higher = more conservative |
| **Segment only if tumor detected** | On | Skips segmentation when the prediction is `notumor` |
| **Grad-CAM ROI threshold** | `0.55` (range `0.30–0.85`) | Fallback localization cutoff when U-Net weights are absent |
| **Overlay strength** | `0.45` (range `0.10–0.90`) | Alpha blending between the MRI and the Grad-CAM heatmap |
| **Show raw heatmap** | Off | Displays the normalized Grad-CAM map without blending |

### Interpreting the output

- **Confidence** is the softmax score of the winning class — it is *not* a calibrated clinical probability.
- **Highlighted Area (%)** is the fraction of pixels above the segmentation threshold, useful for comparing slices, not for measuring tumor volume.
- **Detected Regions** counts external contours in the binary mask; multiple regions may indicate fragmented predictions or multifocal appearance.

---

## Training Your Own Models

All training and evaluation code lives in `notebooks/`. Run them in order.

| Notebook | Environment | Purpose |
|---|---|---|
| `01_exploratory_data_analysis.ipynb` | Local | Class balance, image dimensions, intensity distributions |
| `02_data_preprocessing.ipynb` | Local | Augmentation policy, class weights, `config.json` export |
| `03_resnet50_classification_training.ipynb` | Colab T4 / local GPU | Two-phase ResNet50 training + evaluation |
| `04_unet_segmentation_training.ipynb` | Colab T4 / local GPU | 4-level U-Net training on Figshare MRI + masks |
| `05_model_evaluation_and_gradcam.ipynb` | Local | Test-set metrics, confusion matrix, Grad-CAM and segmentation checks |

### Classifier training (`03`)

The notebook builds an ImageNet-pretrained ResNet50 (`include_top=False`) with `GlobalAveragePooling2D`, `BatchNormalization`, `Dense`, and `Dropout`, followed by a 4-unit softmax head. Training is two-phase:

- **Phase 1 — head warmup:** frozen backbone, `lr = 1e-3`, up to 12 epochs.
- **Phase 2 — fine-tuning:** top 40 layers unfrozen, `lr = 1e-4`, up to 20 epochs, with `EarlyStopping`, `ModelCheckpoint`, and `ReduceLROnPlateau`.

On Google Colab, the notebook can either:

- restore a dataset zip from Google Drive at `/content/drive/MyDrive/brain_tumor_dataset.zip`, or
- download the Hugging Face mirror (`Hemg/Brain-Tumor-MRI-Dataset`) automatically.

The resulting artifact must be saved as `models/resnet50_classifier.keras` (the notebook writes to `/content/` on Colab, then downloads/exports it).

### Segmentation training (`04`)

The U-Net uses a symmetric encoder–decoder (`32 → 64 → 128 → 256 → 512` bottleneck, then mirrored upsampling with skip connections) and a `1×1` sigmoid output. It is trained on `160 × 160` Figshare slices with a combined **Dice + BCE** loss and monitored with Dice and IoU.

Artifacts:

- `unet_segmentation.keras` → place in `models/`.
- The app reads the input shape directly from the model, so a differently sized U-Net still works as long as it is grayscale (`H × W × 1`).

### Training data layout (classification)

```text
dataset/
├── Train/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
└── Test/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

Keep `dataset/` at the repository root. It is already gitignored.

---

## Benchmark Results

### Overall classification performance

Evaluated on **1,405** stratified test scans across all four classes using `resnet50.preprocess_input`.

| Metric | Score |
|---|---:|
| Best train accuracy | **99.69%** |
| Best validation accuracy | **98.13%** |
| **Test accuracy** | **98.01%** |
| Test precision (weighted) | 98.02% |
| Test recall (weighted) | 98.01% |
| Test F1 (weighted) | 98.00% |

### Per-class performance

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Glioma | 0.98 | 0.98 | 0.98 | 324 |
| Meningioma | 0.98 | 0.95 | 0.96 | 329 |
| No Tumor | 0.99 | 0.99 | 0.99 | 400 |
| Pituitary | 0.96 | 1.00 | 0.98 | 352 |

> Metrics reflect the public datasets used for training and evaluation. Performance on external scanners, acquisition protocols, or patient populations may differ.

---

## Datasets

1. **Classification — Mendeley Brain Tumor MRI Dataset**
   - 12,064 images (9,650 train / 2,414 test)
   - https://data.mendeley.com/datasets/zwr4ntf94j/5
2. **Classification mirror — Hugging Face**
   - `Hemg/Brain-Tumor-MRI-Dataset` (7,023 images, 80/20 stratified split)
   - https://huggingface.co/datasets/Hemg/Brain-Tumor-MRI-Dataset
3. **Segmentation — Figshare Brain Tumor Dataset (Cheng et al.)**
   - 3,064 T1-CE MRI slices with binary tumor masks
   - https://huggingface.co/datasets/MedOtter/Figshare_Brain_Tumor

Datasets are **not redistributed** with this repository. Review and comply with each dataset's license before use.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `Classifier model not found at .../models/resnet50_classifier.keras` | Weights not downloaded | Copy the trained `.keras` file into `models/` (see [Model Artifacts](#model-artifacts)) |
| `ImportError: libGL.so.1: cannot open shared object file` | Headless OpenCV missing a system library (Linux) | `sudo apt-get update && sudo apt-get install -y libgl1` |
| `streamlit: command not found` | Virtual environment not activated or PATH issue | Activate the venv and run `python -m streamlit run app/app.py` |
| PowerShell refuses to activate the venv | Execution policy | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` |
| `ERROR: No matching distribution found for tensorflow` | Unsupported Python version or 32-bit interpreter | Use 64-bit Python 3.10–3.12 |
| Port `8501` already in use | Another Streamlit instance is running | `python -m streamlit run app/app.py --server.port 8502` |
| First prediction is slow | TensorFlow model loading and graph tracing | Wait for warmup; subsequent predictions are faster |
| Grad-CAM tab shows a warning | Model has no `Conv2D`/`DepthwiseConv2D` layer | Use a convolutional backbone (the bundled ResNet50 works) |
| `run_app.bat` closes immediately | Virtual environment name or path mismatch | Rename the venv to `brain_tumor_env` or run Streamlit manually |
| Low confidence / odd predictions | Input is not a T1-weighted brain MRI slice, or heavy preprocessing | Use a single axial/coronal T1 slice; try toggling CLAHE |

---

## Deployment Notes

### Streamlit Community Cloud

1. Push the repository to GitHub (done).
2. Create a new app pointing to `app/app.py` with Python 3.11.
3. `packages.txt` is picked up automatically and installs `libgl1` on the Linux builder.
4. **Important:** because the `.keras` weights are not in Git, the cloud app cannot load them by default. Choose one:
   - host the weights and download them at startup into `models/`,
   - use Git LFS in the deployment branch, or
   - attach them as release assets and add a bootstrap step.

### Linux server

```bash
python3 -m venv brain_tumor_env
source brain_tumor_env/bin/activate
pip install -r requirements.txt
sudo apt-get install -y libgl1
python -m streamlit run app/app.py --server.address 0.0.0.0 --server.port 8501
```

For production, place the app behind a reverse proxy (Nginx/Caddy) and avoid exposing Streamlit directly to the public internet.

### Model versioning

Keep model artifacts and metadata in sync. If you retrain with a different input size or class order:

- update `models/classifier_meta.json` (`architecture`, `input_size`, `preprocess`), and
- update `models/class_indices.json` to match the training label mapping.

The app reads both files at startup.

---

## Contributing

Contributions that improve correctness, reproducibility, or usability are welcome.

1. Fork the repository and create a feature branch:
   ```bash
   git checkout -b feature/your-change
   ```
2. Follow the existing project structure and keep inference behavior metadata-driven.
3. Test the app locally before opening a pull request:
   ```bash
   python -m streamlit run app/app.py
   ```
4. Open a pull request describing the change, the motivation, and any impact on model contracts.

**Do not commit** datasets, patient data, virtual environments, or trained weights to Git.

---

## License & Disclaimer

This repository does **not** currently include an open-source license file. Contact the maintainer before redistributing or using it commercially.

> **Medical disclaimer:** This software is developed strictly for academic, educational, and research purposes. Predictions, saliency maps, segmentation masks, and generated reports must not be used as a substitute for professional medical diagnosis, treatment planning, or clinical decision-making.

**Limitations**

- The system analyzes **single 2D MRI slices**, not volumetric studies.
- Models were trained on public research datasets; generalization to other scanners, protocols, and populations is not guaranteed.
- Confidence scores are softmax outputs and are not clinically calibrated.

---

## Author

**Wael Abdellatif**
GitHub: [@wael-abdellatif](https://github.com/wael-abdellatif)

Repository: https://github.com/wael-abdellatif/brain_tumor_detection
