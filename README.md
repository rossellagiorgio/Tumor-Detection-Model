# Brain Tumor Detection from CT and MRI (CNN from scratch)

## Overview

This project implements three Convolutional Neural Network (CNN) models trained from scratch for brain tumor detection and classification from 2D medical images:

- **CT binary**: healthy vs. tumor classification on CT scans
- **MRI binary**: healthy vs. tumor classification on MRI scans
- **MRI multiclass**: 4-class classification on MRI scans (healthy / glioma / meningioma / pituitary)

The dataset is available on [Kaggle](https://www.kaggle.com/datasets/murtozalikhon/brain-tumor-multimodal-image-ct-and-mri/data).
All models share the same architecture and are trained independently on their respective datasets.

Train/validation/test split: random, at image level. The dataset has no patient identifiers, so images from the same patient may appear in both training and test sets.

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

### Error analysis 
<p align="center">
  <img src="confusion_matrix_mri_multiclass1.png" alt="MRI multiclass confusion matrix" width="450">
</p>
- **CT binary**: strong and stable performance (AUC 0.99, accuracy 95.5%), with a minimal train/validation gap throughout training. The main limitation is 26 false negatives (sensitivity 92.5%), which could be reduced by lowering the classification threshold, trading some precision for fewer missed tumors.

- **MRI binary**: comparable discrimination (AUC 0.99, accuracy 95.1%) with a more balanced error distribution (18 false negatives, 19 false positives) and higher sensitivity (96%). Training is noisier because of the greater variability of the MRI dataset, but converges within 60 epochs.

- **MRI multiclass**: the most challenging task (accuracy 84%, macro F1 0.80). Healthy (97%) and pituitary (91%) are recognized reliably. Glioma is the hardest class: 39% of gliomas are predicted as meningioma, the main source of error. 14% of meningiomas are predicted as healthy. In a clinical setting, these missed tumors would be the most costly errors.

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

## Next steps
- Longer training for the multiclass model; class weights or targeted augmentation for glioma and meningioma
- Comparison with a pretrained backbone (transfer learning)
- Patient-level split, if a dataset with patient IDs becomes available
