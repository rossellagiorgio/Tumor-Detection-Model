# Tumor Detection Model
MRI and CT Tumor Detection Deep Learning Problem -- Computer Vision

## Overview

This project implements three Convolutional Neural Network (CNN) models trained from scratch for brain tumor detection and classification from 2D medical images:

- **CT binary**: healthy vs. tumor classification on CT scans
- **MRI binary**: healthy vs. tumor classification on MRI scans
- **MRI multiclass**: 4-class classification on MRI scans (healthy / glioma / meningioma / pituitary)

The dataset is available on [Kaggle](https://www.kaggle.com/datasets/murtozalikhon/brain-tumor-multimodal-image-ct-and-mri/data).
All models share the same architecture and are trained independently on their respective datasets.

## Results

### Binary models

| Model | Accuracy | AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| CT binary | 96% | 0.99 | 0.98 | 0.93 | 0.95 |
| MRI binary | 95% | 0.99 | 0.96 | 0.96 | 0.96 |

### MRI multiclass

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Healthy | 0.91 | 0.97 | 0.94 | 300 |
| Glioma | 0.83 | 0.56 | 0.67 | 101 |
| Meningioma | 0.71 | 0.72 | 0.72 | 167 |
| Pituitary | 0.83 | 0.91 | 0.87 | 94 |
| **Overall (weighted)** | **0.83** | **0.84** | **0.83** | **662** |

## Model Architecture

Each model is a sequential CNN with the following structure:

- **Data augmentation**: random horizontal flip, zoom
- **Feature extraction**: 3 convolutional blocks with increasing filters (32 → 64 → 128), each followed by MaxPooling2D
- **Regularization**: Dropout(0.2) after the deepest conv block, Dropout(0.3) before the output layer
- **Classifier head**: GlobalAveragePooling2D → Dense(128, ReLU) → output layer
- **Output**: sigmoid (binary) or softmax (multiclass)
- **Optimizer**: Adam (lr=1e-3)

## Requirements

```
tensorflow >= 2.10
numpy
matplotlib
scikit-learn
```