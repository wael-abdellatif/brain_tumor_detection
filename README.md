<div align="center">

# Brain Tumor MRI Analysis

Classify a brain MRI scan, see what the model looked at, and outline the tumor, all in one step.

[![Python](https://img.shields.io/badge/Python-3.11-0F4A3C?style=flat-square&logo=python&logoColor=C9F2DD)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-0F4A3C?style=flat-square&logo=tensorflow&logoColor=C9F2DD)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-0F4A3C?style=flat-square&logo=streamlit&logoColor=C9F2DD)](https://streamlit.io/)
[![Test accuracy](https://img.shields.io/badge/Test_accuracy-98.01%25-FF7A50?style=flat-square)](#results)
[![Median Dice](https://img.shields.io/badge/U--Net_median_Dice-86.4%25-FF7A50?style=flat-square)](#results)

[Get started](#get-started) | [Results](#results) | [How it works](#how-it-works) | [Notebooks](#notebooks) | [Team](#team) | [Architecture](docs/ARCHITECTURE.md)

<img src="docs/screenshots/app-segmentation.png" alt="The app showing a meningioma found on an axial MRI scan, with the tumor outlined in coral" width="900">

</div>

## What it does

- **Classifies the scan** as glioma, meningioma, pituitary tumor, or no tumor, using a fine-tuned ResNet50.
- **Shows the model's attention** with Grad-CAM, a coarse heatmap of the areas that influenced the prediction.
- **Outlines the tumor** pixel by pixel with a U-Net, and reports its area and the number of regions.
- **Creates a report** you can download as a PNG.

<table>
<tr>
<td width="50%"><img src="docs/screenshots/app-compare.png" alt="Compare view with the input scan, Grad-CAM heatmap, and U-Net outline side by side"></td>
<td width="50%"><img src="docs/screenshots/report.png" alt="Downloadable PNG report with the finding, probabilities, and three figures"></td>
</tr>
<tr>
<td align="center">Compare view</td>
<td align="center">Downloadable report</td>
</tr>
</table>

## Get started

You need [Python 3.11](https://www.python.org/downloads/) and [Git LFS](https://git-lfs.com/). The trained models (about 324 MB) are stored with Git LFS; without it you get small placeholder files and the app can't load them.

```powershell
git lfs install
git clone https://github.com/wael-abdellatif/brain_tumor_detection.git
cd brain_tumor_detection
py -3.11 -m venv brain_tumor_env
.\brain_tumor_env\Scripts\python.exe -m pip install -r requirements.txt
```

Then double-click [`run_app.bat`](run_app.bat), or run:

```powershell
.\brain_tumor_env\Scripts\python.exe -m streamlit run app/app.py
```

The app opens at `http://localhost:8501`. The first start can take up to a minute while TensorFlow loads.

1. Upload a JPG, PNG, or WEBP scan, or open one of the four sample scans.
2. Select **Analyze scan**.
3. Switch between **Original**, **Grad-CAM**, **Tumor outline**, and **Compare**.
4. Select **Download report** to save the result.

If the classifier file is missing, the app starts in demo mode: the sample scans show stored results, marked with a "Demo data" label.

## How it works

```mermaid
flowchart LR
    A[MRI scan] --> B[ResNet50 classifier<br/>224 x 224]
    B --> C[Class and confidence]
    B --> D[Grad-CAM heatmap]
    C -->|Tumor found| E[U-Net segmentation<br/>160 x 160]
    E --> F[Outline, area, regions]
    C --> G[PNG report]
    D --> G
    F --> G
```

| Model | Input | Details |
|---|---|---|
| ResNet50 classifier | 224 x 224 RGB | ImageNet weights, new classification head, then fine-tuning of the last 40 layers |
| U-Net segmenter | 160 x 160 grayscale | Four levels with skip connections, trained with a combined BCE and Dice loss |

An optional CLAHE setting enhances contrast before analysis. It is off by default because the models were trained without it. For the full design, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Results

### Classification

Reported from training, on 1,405 held-out test scans:

| Class | Precision | Recall | F1 | Scans |
|---|---:|---:|---:|---:|
| Glioma | 0.98 | 0.98 | 0.98 | 324 |
| Meningioma | 0.98 | 0.95 | 0.96 | 329 |
| No tumor | 0.99 | 0.99 | 0.99 | 400 |
| Pituitary | 0.96 | 1.00 | 0.98 | 352 |
| **Overall accuracy** | | | **98.01%** | **1,405** |

### Segmentation

Measured with the model in this repository on the 542 scans of the Figshare test split, at a 0.50 threshold:

| Tumor type | Mean Dice | Scans |
|---|---:|---:|
| Pituitary | 83.7% | 185 |
| Meningioma | 83.0% | 112 |
| Glioma | 60.6% | 245 |
| **All** | **73.1%** (median 86.4%) | **542** |

Mean IoU is 64.6%.

### Known limits

- Glioma outlines are the least reliable; 12.9% of all test scans score below 0.30 Dice.
- Grad-CAM is a coarse 7 x 7 map. It shows what influenced the classifier, and it often doesn't line up with the tumor itself.
- The U-Net can mark small false regions on healthy scans, so by default it runs only when the classifier finds a tumor.

## Notebooks

| Notebook | What it covers |
|---|---|
| [01 Exploratory data analysis](notebooks/01_exploratory_data_analysis.ipynb) | Class balance, image sizes, and pixel intensity |
| [02 Data preprocessing](notebooks/02_data_preprocessing.ipynb) | Resizing, augmentation, and class weights |
| [03 ResNet50 training](notebooks/03_resnet50_classification_training.ipynb) | Two-phase transfer learning |
| [04 U-Net training](notebooks/04_unet_segmentation_training.ipynb) | Tumor segmentation with Dice and IoU |
| [05 Evaluation and Grad-CAM](notebooks/05_model_evaluation_and_gradcam.ipynb) | Test metrics, confusion matrix, and heatmaps |

### Datasets

- [Brain Tumor MRI Dataset, Mendeley Data](https://data.mendeley.com/datasets/zwr4ntf94j/5): 12,064 scans, used in notebooks 01 and 02
- [Brain-Tumor-MRI-Dataset, Hugging Face](https://huggingface.co/datasets/Hemg/Brain-Tumor-MRI-Dataset): 7,023 scans, the download option in notebook 03
- [Figshare Brain Tumor, Hugging Face](https://huggingface.co/datasets/MedOtter/Figshare_Brain_Tumor): 3,064 scans with tumor masks, used for the U-Net

The datasets aren't included in this repository.

## Project structure

```text
app/          Streamlit app (app.py) and its interface (ui.py)
utils/        Grad-CAM and segmentation code
models/       Trained models and their settings
notebooks/    Data analysis, training, and evaluation
assets/       Sample scans and demo results
design/       Design directions and mockups
docs/         Architecture guide and screenshots
```

## Team

| Name | Area | GitHub |
|---|---|---|
| Yousef Mohamed Mostafa | Data analysis and Streamlit app | [@youssefeng12312](https://github.com/youssefeng12312) |
| Wael Mohamed Abdellatif | ResNet50 training | [@wael-abdellatif](https://github.com/wael-abdellatif) |
| Marwan Mohamed | Data preprocessing | |
| Yousef Mohamed Ali Ahmed | U-Net segmentation | |
| Akram Mahmoud Amer | Evaluation and Grad-CAM | |

## Disclaimer

This project is for academic and research use only. It is not a medical device and does not replace a professional diagnosis.
