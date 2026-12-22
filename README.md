# AI Art Detection System

A hybrid computer vision and deep learning pipeline that distinguishes **AI-generated** artworks from **human-made** artworks by fusing **frozen MobileNetV2 embeddings** with **8 handcrafted image forensics and color/texture features** (including Error Level Analysis, noise pattern residuals, entropy, and colorfulness).

The entire workflow—dataset auditing, Error Level Analysis (ELA) preprocessing, feature extraction, embedding sanity checks, near-duplicate detection, hybrid neural network training, evaluation, and interactive inference—is implemented in [`CV_Project_AI_art_detector.ipynb`](CV_Project_AI_art_detector.ipynb).

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Dataset & Splits](#dataset--splits)
- [Feature Engineering](#feature-engineering)
  - [Error Level Analysis (ELA)](#error-level-analysis-ela)
  - [Handcrafted Features](#handcrafted-features)
  - [Deep Visual Embeddings](#deep-visual-embeddings)
- [Sanity Check & Near-Duplicate Audit](#sanity-check--near-duplicate-audit)
- [Results](#results)
  - [Validation Performance](#validation-performance)
  - [Test Set Performance](#test-set-performance)
  - [Per-Class Test Report (Seed 0)](#per-class-test-report-seed-0)
  - [Sample Inference](#sample-inference)
- [Repository Structure](#repository-structure)
- [Running the Notebook](#running-the-notebook)
- [Tech Stack](#tech-stack)
- [Reference](#reference)

---

## Overview

Rather than relying on end-to-end fine-tuning of a large CNN or purely handcrafted heuristics, this project combines two complementary signals:

1. **Semantic & stylistic representation:** 1,280-dimensional features extracted from a frozen ImageNet-pretrained `MobileNetV2` backbone.
2. **Low-level forensic & statistical cues:** 8 handcrafted features capturing JPEG recompression artifacts (ELA), high-frequency residuals, noise patterns, entropy, and color statistics.

A lightweight trainable fusion MLP combines both branches and achieves **0.9741 ± 0.0017 ROC-AUC** and **90.82% ± 0.26% accuracy** across three random seeds on the held-out test set.

---

## Architecture

```text
Input Image (224 × 224 × 3 RGB)
 ├── Branch 1: Frozen MobileNetV2 (ImageNet, include_top=False, pooling="avg")
 │    └── 1,280-d embedding
 │
 └── Branch 2: Handcrafted Forensics & Visual Features
      └── 8 features (StandardScaler fit on train split only)
           └── Dense(16, ReLU)  [144 params]
                │
                ▼
      Concatenate [1,280 + 16 = 1,296-d]
                │
      Dense(64, ReLU)           [83,008 params]
                │
      Dropout(0.3)
                │
      Dense(1, Sigmoid)         [65 params]  →  P(AI-generated)
```

- **Trainable head parameters:** 83,217 (MobileNetV2 backbone stays frozen)
- **Optimizer:** Adam (`lr=1e-3`)
- **Loss:** Binary cross-entropy
- **Training setup:** Batch size `128`, up to `20` epochs, `EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)`
- **Reproducibility:** Evaluated across 3 random seeds (`0`, `1`, `2`)

---

## Dataset & Splits

The raw dataset archive (`ai_art_classification.zip`) contains:

- `train/AI_GENERATED/` — labeled AI-generated images (`label = 1`)
- `train/NON_AI_GENERATED/` — labeled human-made images (`label = 0`)
- `test/` — unlabeled images with numeric filenames (not used for evaluation)

Because the provided `test/` folder lacks labels, the notebook creates its own **stratified 80% / 10% / 10% split** (`random_state=42`) from the labeled training folders and saves the splits to CSV (`train_split.csv`, `val_split.csv`, `test_split.csv`):

| Split | Images | Share |
| --- | ---: | ---: |
| Train | 14,894 | 80% |
| Validation | 1,862 | 10% |
| Test | 1,862 | 10% (829 Human / 1,033 AI) |
| **Total** | **18,618** | **100%** |

The class distribution is approximately **55.5% AI-generated / 44.5% human-made** across splits. A 600-image-per-class audit also records image format, width, height, and file size (KB).

---

## Feature Engineering

### Error Level Analysis (ELA)

1. Convert each image to RGB and recompress in memory as JPEG at **quality 90**.
2. Compute the absolute pixel-wise difference against the original RGB image via `PIL.ImageChops.difference`.
3. Rescale the maximum channel difference to `[0, 255]`, resize to `224 × 224` (bilinear), and store losslessly as PNG.

In the notebook's univariate ELA evaluation note (training split):

| Feature | ROC-AUC | Inverted AUC | AI Mean | Human Mean |
| --- | ---: | ---: | ---: | ---: |
| Mean ELA intensity | 0.287 | 0.713 | 11.90 | 15.17 |
| Std of ELA intensity | 0.273 | 0.727 | 11.29 | 13.03 |

Human-made images exhibited higher ELA intensity and variance than AI-generated images in this dataset, giving ELA useful inverse discriminative signal.

### Handcrafted Features

`feats_one()` computes 16 candidate features (`ela_mean`, `ela_std`, `ela_p99`, `ela_zero_frac`, `ela_border_ratio`, `ela_block_std`, `resid_std`, `resid_kurtosis`, `median_resid_std`, `npr_mean_abs`, `npr_std`, `sharpness`, `edge_density`, `entropy`, `saturation`, `colorfulness`). **8 features** are selected for the hybrid model and standardized using a `StandardScaler` fit strictly on the training split:

| Feature | Description |
| --- | --- |
| `ela_mean` | Mean pixel intensity across the ELA map |
| `ela_std` | Standard deviation of the ELA map |
| `ela_p99` | 99th percentile of channel-averaged ELA intensity |
| `entropy` | Shannon entropy of the grayscale intensity histogram |
| `colorfulness` | Hasler–Süsstrunk colorfulness metric from `R−G` and `0.5(R+G)−B` channels |
| `npr_std` | Standard deviation of the 2× nearest-neighbor noise pattern residual |
| `resid_std` | Standard deviation of the high-pass residual (`gray − GaussianBlur(gray, 5×5, σ=1.0)`) |
| `saturation` | Mean HSV saturation normalized to `[0, 1]` |

*(The notebook also contains commented-out exploratory cells for multi-scale DCT and radially averaged FFT frequency analysis at `128 × 128` and `256 × 256`.)*

### Deep Visual Embeddings

RGB images resized to `224 × 224` are preprocessed with `mobilenet_v2.preprocess_input` and passed through a frozen `MobileNetV2` (`weights="imagenet"`, `include_top=False`, `pooling="avg"`) to produce **1,280-d float32 embeddings** cached as `.npy` files.

---

## Sanity Check & Near-Duplicate Audit

Before training the hybrid network, the notebook validates the cached embeddings:

- **Signal check (Logistic Regression on embeddings only, `C=0.1`):**
  - Validation ROC-AUC: **0.958**
  - Validation Accuracy: **0.888**
- **Near-duplicate audit (cosine similarity to nearest training embedding):**

| Split | Median | 99th Percentile | Max | Neighbors > 0.99 | Neighbors > 0.999 | Same-Label Rate (> 0.99) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 0.671 | 0.822 | 1.0000 | 4 / 1,862 | 4 / 1,862 | 1.00 |
| Test | 0.671 | 0.823 | 1.0000 | 3 / 1,862 | 3 / 1,862 | 1.00 |

Only a tiny fraction of validation/test images (~0.2%) have near-duplicate matches in the training set, confirming minimal split leakage.

---

## Results

### Validation Performance

| Seed | ROC-AUC | Accuracy | F1 Score | Epochs |
| :---: | ---: | ---: | ---: | ---: |
| 0 | 0.9689 | 0.8926 | 0.9082 | 8 |
| 1 | 0.9660 | 0.8996 | 0.9084 | 5 |
| 2 | 0.9719 | 0.9108 | 0.9202 | 11 |
| **Mean ± Std** | **0.9690 ± 0.0024** | **0.9010** | **0.9122** | — |

Overfitting check (Seed 0 learning curve run): **Train AUC = 0.987** vs. **Val AUC = 0.969**.

### Test Set Performance

| Seed | ROC-AUC | Accuracy | Precision | Recall | F1 Score |
| :---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.9755 | 0.9049 | 0.8741 | 0.9681 | 0.9187 |
| 1 | 0.9717 | 0.9082 | 0.9209 | 0.9129 | 0.9169 |
| 2 | 0.9752 | 0.9114 | 0.9087 | 0.9342 | 0.9212 |
| **Mean ± Std** | **0.9741 ± 0.0017** | **0.9082 ± 0.0026** | **0.9012 ± 0.0198** | **0.9384 ± 0.0227** | **0.9189 ± 0.0018** |

**Mean test confusion matrix** `[[TN, FP], [FN, TP]]` (averaged over 3 seeds):

```text
                Predicted Human    Predicted AI
Actual Human         721.7            107.3
Actual AI             63.7            969.3
```

### Per-Class Test Report (Seed 0)

| Class | Precision | Recall | F1-Score | Support |
| --- | ---: | ---: | ---: | ---: |
| Human | 0.9540 | 0.8263 | 0.8856 | 829 |
| AI | 0.8741 | 0.9681 | 0.9187 | 1,033 |
| **Accuracy** | — | — | **0.9049** | **1,862** |
| **Macro Avg** | 0.9141 | 0.8972 | 0.9021 | 1,862 |
| **Weighted Avg** | 0.9097 | 0.9049 | 0.9040 | 1,862 |

- **ROC-AUC (Seed 0):** `0.9755`

### Sample Inference

Running the interactive upload classifier (last notebook cell) on `AI Utopia_ A Brighter Tomorrow.png` produced:

- **Prediction:** `AI GENERATED`
- **AI score:** `98.55%`
- **Human score:** `1.45%`

---

## Repository Structure

```text
.
├── CV_Project_AI_art_detector.ipynb   # Full Colab pipeline: preprocessing, features, model & inference
└── README.md                          # Project documentation
```

---

## Running the Notebook

The notebook is written for **Google Colab** with **Google Drive** storage (`/content/drive/MyDrive/`). Dataset archives, cached `.npy` arrays, split CSVs, and the trained model (`art_classifier.keras`) are not committed to this repository.

1. Upload `ai_art_classification.zip` to `/content/drive/MyDrive/`.
2. Open [`CV_Project_AI_art_detector.ipynb`](CV_Project_AI_art_detector.ipynb) in Google Colab.
3. Run the pipeline in logical order:
   - **Data setup & splitting** (Cells 2–10): extract the zip, verify folders, audit images, and save `train_split.csv`, `val_split.csv`, `test_split.csv`.
   - **Visualization & ELA caching** (Cells 11–17): generate PNG ELA maps and cache resized RGB/ELA NumPy arrays to `art_cache/`. *(Skip re-running the ELA generation cell once cached.)*
   - **Quick reload on reconnect** (Cell 1): copy `art_cache/*.npy` from Drive to `/content/cache/` after a Colab disconnect.
   - **Feature & embedding extraction** (Cells 19, 34, 37–38): compute ELA stats, extract the 8 handcrafted features, and compute frozen MobileNetV2 embeddings. *(Note: Cell 34 expects precomputed `screen_train.npy` and `screen_val.npy` in `art_cache/`—to reproduce from scratch without those files, compute `feats_one` for `train` and `val` just as done for `test`.)*
   - **Audit, training & evaluation** (Cells 40–53): run embedding/near-duplicate checks, evaluate the hybrid model on validation and test sets, plot learning curves and confusion matrix, and save `art_classifier.keras` to Drive.
   - **Inference** (Cell 54): upload any image via `google.colab.files.upload()` to classify it as `AI GENERATED` or `HUMAN MADE`.

---

## Tech Stack

- **Deep Learning:** TensorFlow / Keras (`MobileNetV2`), PyTorch (GPU availability check)
- **Computer Vision & Image Processing:** OpenCV (`cv2`), Pillow (`PIL`), SciPy (`kurtosis`)
- **Data & Evaluation:** NumPy, pandas, scikit-learn (`StandardScaler`, `train_test_split`, `LogisticRegression`, metrics), Matplotlib, tqdm
- **Environment:** Google Colab & Google Drive

---

## Reference

- Kumar, V., & Purohit, A. (2026). *Tuned Attention-Guided Fusion of Deep and Handcrafted Features for Distinguishing AI-Generated and Human-Created Artworks*. Journal of Future Artificial Intelligence and Technologies. DOI: `10.62411/faith.3048-3719-291`.
