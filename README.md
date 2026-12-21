# Brain Tumor MRI Detection, Classification & Segmentation

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Accuracy](https://img.shields.io/badge/Test_Accuracy-98.01%25-00E5FF?style=for-the-badge)
![Segmentation](https://img.shields.io/badge/Segmentation-4--Level_U--Net-7EE787?style=for-the-badge)

An end-to-end medical imaging AI system for **automated brain tumor classification, visual explainability (Grad-CAM), and pixel-level tumor segmentation (U-Net)** from T1-weighted MRI scans, deployed via an interactive **Streamlit** web application.

---

## Visual Pipeline Showcase

![Brain Tumor MRI Pipeline Showcase](assets/pipeline_showcase.png)

---

## Key Capabilities

- **4-Class MRI Classification (`ResNet50`):** Classifies brain MRI scans into **Glioma**, **Meningioma**, **Pituitary Tumor**, or **No Tumor** with **98.01% test accuracy** (weighted F1: **98.00%**).
- **Visual Explainability (`Grad-CAM`):** Highlights the exact spatial regions of the MRI slice driving the classifier's prediction using the deepest convolutional layer (`conv5_block3_3_conv`).
- **Pixel-Level Tumor Segmentation (`U-Net`):** 4-level encoder–decoder U-Net (`160×160` grayscale input) that segments tumor boundaries on positive scans, generating binary masks, contour overlays, highlighted area percentages, and detected region counts (with automatic Grad-CAM ROI fallback if segmentation weights are absent).
- **Clinical Preprocessing & Reporting:** Optional **CLAHE** contrast enhancement, adjustable segmentation and Grad-CAM overlay thresholds, and one-click downloadable **PNG Diagnostic Summary Reports**.

---

## System Pipeline

```mermaid
flowchart LR
    A["Input Brain MRI"] --> B["Optional CLAHE Contrast Enhancement"]
    B --> C["ResNet50 Classifier (224x224)"]
    C --> D["Class Prediction + Confidence"]
    C --> E["Grad-CAM Saliency Map"]
    D -->|"Tumor Detected"| F["U-Net Segmentation (160x160)"]
    F --> G["Binary Mask, Contours & Area %"]
    D --> H["Downloadable PNG Diagnostic Report"]
    E --> H
    G --> H
```

---

## Project Structure

```text
brain_tumor_detection/
├── .streamlit/
│   └── config.toml                                 # Dark UI theme configuration
├── app/
│   └── app.py                                      # Streamlit web application
├── docs/
│   └── ARCHITECTURE.md                             # Technical architecture, models & training guide
├── models/
│   ├── resnet50_classifier.keras                   # Trained ResNet50 4-class classifier (98.01% test acc)
│   ├── unet_segmentation.keras                     # Trained 4-level U-Net segmentation model
│   ├── classifier_meta.json                        # Classifier architecture & preprocessing metadata
│   └── class_indices.json                          # Class label-to-index mapping
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb          # Class balance, dimensions & intensity EDA
│   ├── 02_data_preprocessing.ipynb                 # Augmentation, class weights & config.json export
│   ├── 03_resnet50_classification_training.ipynb   # ResNet50 two-phase training & fine-tuning pipeline
│   ├── 04_unet_segmentation_training.ipynb         # 4-level U-Net segmentation training pipeline
│   ├── 05_model_evaluation_and_gradcam.ipynb       # Test evaluation, Grad-CAM & U-Net verification
│   └── config.json                                 # Saved preprocessing & class-weight configuration
├── utils/
│   ├── __init__.py
│   ├── gradcam.py                                  # Grad-CAM & ResNet50 preprocessing helpers
│   └── segmentation.py                             # U-Net inference, CLAHE & Grad-CAM ROI helpers
├── dataset/                                        # Local MRI dataset (Train / Test, gitignored)
├── test_samples/                                   # 24 labeled sample MRI scans (gitignored)
├── .gitignore
├── packages.txt                                    # System dependencies (libgl1 for OpenCV)
├── requirements.txt                                # Python dependencies
├── run_app.bat                                     # One-click Windows Streamlit launcher
└── README.md
```

---

## Benchmark Results

### Overall Classification Performance (`resnet50_classifier.keras`)

Evaluated on **1,405** stratified test MRI scans across all 4 classes (`glioma`, `meningioma`, `notumor`, `pituitary`) using `keras.applications.resnet50.preprocess_input`:

| Metric | Score |
|---|---:|
| **Best Train Accuracy** | **99.69%** |
| **Best Validation Accuracy** | **98.13%** |
| **Test Accuracy** | **98.01%** |
| **Test Precision (Weighted)** | **98.02%** |
| **Test Recall (Weighted)** | **98.01%** |
| **Test F1 Score (Weighted)** | **98.00%** |

### Per-Class Test Performance

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| **Glioma** | 0.98 | 0.98 | 0.98 | 324 |
| **Meningioma** | 0.98 | 0.95 | 0.96 | 329 |
| **No Tumor** | 0.99 | 0.99 | 0.99 | 400 |
| **Pituitary** | 0.96 | 1.00 | 0.98 | 352 |

---

## Datasets

1. **Classification Dataset (Local `dataset/`):**
   - **Mendeley Brain Tumor MRI Dataset** (`12,064` images: `9,650` Train / `2,414` Test) — `https://data.mendeley.com/datasets/zwr4ntf94j/5`
   - **Hugging Face Mirror (Colab Pipeline in `03_resnet50_classification_training.ipynb`):** `Hemg/Brain-Tumor-MRI-Dataset` (`7,023` images, 80/20 stratified split)
2. **Segmentation Dataset (`04_unet_segmentation_training.ipynb`):**
   - **Figshare Brain Tumor Dataset (Cheng et al.)** via Hugging Face (`MedOtter/Figshare_Brain_Tumor` — `3,064` T1-CE MRI slices with binary tumor masks)

---

## Quick Start (Windows)

### Option A — One-Click Launch

Double-click [`run_app.bat`](run_app.bat) in the project root to start the Streamlit server using the local `brain_tumor_env` virtual environment, then open `http://localhost:8501`.

### Option B — PowerShell Launch

```powershell
cd D:\brain_tumor_detection
.\brain_tumor_env\Scripts\python.exe -m streamlit run app/app.py
```

### Fresh Setup on Another Machine

```powershell
git clone https://github.com/wael-abdellatif/brain_tumor_detection.git
cd brain_tumor_detection
python -m venv brain_tumor_env
.\brain_tumor_env\Scripts\Activate.ps1
pip install -r requirements.txt
```

Place the trained model artifacts (`resnet50_classifier.keras`, `unet_segmentation.keras`, `classifier_meta.json`, `class_indices.json`) inside `models/` (or train them on Google Colab T4 GPU using notebooks `03` and `04`), then launch the app:

```powershell
streamlit run app/app.py
```

### Demo mode

If `models/resnet50_classifier.keras` is missing, the app starts in **demo mode**: the four sample scans in `assets/samples/` show stored results from `assets/demo/`, and a "Demo data" label appears in the top bar. Demo mode switches off by itself once the model files are in `models/`; no code changes are needed.

### Using the app

1. Upload an MRI scan from the sidebar, or open one of the sample scans.
2. Select **Analyze scan** — classification, Grad-CAM, U-Net segmentation, and the report run in one pass.
3. Switch between **Original**, **Grad-CAM**, **Segmentation**, and **Compare** views; download the PNG report from the findings panel.

The UI layer lives in `app/ui.py` (styles, HTML fragments, report); the static design reference is `design/mockup.html`.

---

## Documentation & Notebooks

- See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for end-to-end inference details, preprocessing contracts, model specifications, and training workflows.
- Run notebooks in [`notebooks/`](notebooks/) sequentially from `01` to `05`.

---

## Disclaimer

> This software is developed strictly for **academic, educational, and research purposes**. Predictions, saliency maps, and segmentation masks must not be used as a substitute for professional medical diagnosis.
