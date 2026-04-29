# Advanced Wafer Defect Categorization using ResNet-18 with Transfer Learning

> **ECE Neural Networks — Spring 2026 | NC State University | Team 107**  
> Bevan Jebanesan Noble Anbunesan · Manoj Mohanraj · Saravana Ruban Chermakani

---

## Overview

This project implements an automated multi-label wafer defect classification system using ResNet-18 with transfer learning on the MixedWM38 dataset. In semiconductor manufacturing, wafer maps must be inspected for defect patterns to diagnose equipment failures. Manual inspection is slow and does not scale — this system classifies up to **8 simultaneous defect types per wafer** in milliseconds.

Our key contributions beyond the original Wang et al. 2020 baseline:
- **Multi-label formulation** — correctly models wafers with 2–4 simultaneous defect types (79% of samples)
- **ResNet-18 with transfer learning** — trained on full dataset, resolves vanishing gradient ceiling of the shallow baseline
- **Grad-CAM interpretability** — generates a separate spatial heatmap per predicted defect class, showing *where* on the wafer each defect was detected

---

## Results

| Model | Train Samples | Exact Match | Macro F1 | Near-Full F1 |
|-------|--------------|-------------|----------|--------------|
| Baseline CNN (Wang et al. 2020) | 5,000 | 93.20% | 0.9760 | 0.915 |
| **ResNet-18 + Transfer Learning** | 30,412 | **98.66%** | **0.9880** | **0.936** |
| Improvement | 6× more data | **+5.46%** | +0.012 | +0.020 |

---

## Dataset

**MixedWM38** — Wang et al., IEEE Transactions on Semiconductor Manufacturing, 2020  
- 38,015 real-world wafer maps
- 8 defect classes: `Center`, `Donut`, `Edge-Loc`, `Edge-Ring`, `Loc`, `Near-Full`, `Random`, `Scratch`
- Input: 52×52 grayscale grid (0 = empty, 1 = pass, 2 = fail)
- Output: 8-dimensional binary vector (multi-label)
- 79% of samples have 2 or more simultaneous defect types

**Download:** [Kaggle — co1d7era/mixedtype-wafer-defect-datasets](https://www.kaggle.com/datasets/co1d7era/mixedtype-wafer-defect-datasets)

---

## Repository Structure

```
team107-wafer-defect/
│
├── Team107_FinalNotebook.ipynb     # Main notebook — run all cells top to bottom
│
├── figures/
│   ├── fig1_eda.png                # EDA: class distribution + multi-label samples
│   ├── fig3_training_curves.png    # Baseline vs ResNet training curves
│   ├── fig4_perclass_f1.png        # Per-class F1 comparison bar chart
│   ├── fig5_gradcam_multilabel.png # Grad-CAM heatmaps (3-defect wafer)
│   └── fig6_gradcam_correct_vs_wrong.png  # Correct vs misclassified Grad-CAM
│
├── weights/
│   ├── baseline_final.pth          # Saved baseline CNN weights
│   └── resnet18_final.pth          # Saved ResNet-18 weights
│
├── Final_PPT_Team107.pptx          # Final project presentation poster
│
└── README.md
```

---

## How to Run

### 1. Open in Google Colab
Upload `Team107_FinalNotebook.ipynb` to [colab.research.google.com](https://colab.research.google.com)

### 2. Enable GPU
`Runtime → Change runtime type → Hardware accelerator → T4 GPU → Save`

### 3. Get your Kaggle API key
`kaggle.com → Settings → API → Create New Token` — downloads `kaggle.json`

### 4. Run all cells
`Runtime → Run all`

The notebook will prompt you to upload `kaggle.json` in Cell 2, then automatically downloads the dataset and runs everything end to end. Total runtime: approximately **20–25 minutes** on a T4 GPU.

### Outputs produced
All figures and model weights are saved automatically:

| File | Description |
|------|-------------|
| `fig1_eda.png` | Class distribution and sample wafer maps |
| `fig3_training_curves.png` | Exact match accuracy and Macro F1 over training epochs |
| `fig4_perclass_f1.png` | Per-class F1 score comparison: Baseline vs ResNet-18 |
| `fig5_gradcam_multilabel.png` | Grad-CAM heatmaps for each predicted defect on a 3-class wafer |
| `fig6_gradcam_correct_vs_wrong.png` | Grad-CAM on a correctly classified vs misclassified sample |
| `baseline_final.pth` | Baseline CNN trained weights |
| `resnet18_final.pth` | ResNet-18 fine-tuned weights |

---

## Model Architecture

### Baseline CNN — Wang et al. 2020 (Reimplementation)
```
Input (52×52) → Conv32-BN-ReLU → Conv64-BN-ReLU → Conv128-BN-ReLU
             → Conv256-BN-ReLU → Conv128-BN-ReLU → GlobalAvgPool → FC(8)
```
- 685,128 parameters
- No pretrained weights — random initialization
- Trained on 5,000 samples (matches original paper's limited-data regime)
- Loss: `BCEWithLogitsLoss`
- Optimizer: `Adam lr=0.001`, 30 epochs

### ResNet-18 + Transfer Learning
```
Modified ResNet-18:
  conv1: 7×7 stride-2  →  3×3 stride-1   (preserves spatial detail for small inputs)
  maxpool               →  Identity        (removes aggressive early downsampling)
  fc: Linear(512→1000)  →  Dropout(0.4) + Linear(512→8)

Pretrained weights: ImageNet (IMAGENET1K_V1)
```
- 11,172,936 parameters
- **Phase 1** (epochs 1–5): backbone frozen, head only, `Adam lr=1e-3`
- **Phase 2** (epochs 6–15): all layers, `Adam lr=1e-4`, `CosineAnnealingLR`
- Trained on 30,412 samples (full training set)

---

## Task Formulation

| Component | Choice | Rationale |
|-----------|--------|-----------|
| Loss | `BCEWithLogitsLoss` | Labels are not mutually exclusive — standard CE is incorrect for multi-label |
| Prediction | `sigmoid(logit) > 0.5` | Each of 8 outputs thresholded independently |
| Primary metric | Exact Match Accuracy | All 8 labels must be simultaneously correct — mirrors manufacturing requirements |
| Secondary metric | Macro F1 | Weights all 8 classes equally — prevents majority classes from masking rare defect failure |

---

## Grad-CAM Interpretability

Grad-CAM (Selvaraju et al., ICCV 2017) generates a spatial heatmap by backpropagating the gradient of a target output class through the final convolutional layer and weighting feature map activations by those gradients.

We generate **one heatmap per predicted defect class**, revealing where on the wafer each pattern was detected:

- **Edge-Ring** → activation concentrates along the circular wafer boundary ✓
- **Loc** → activation localizes to a specific cluster region ✓
- **Random** → diffuse activation across the full surface ✓

For misclassified samples, Grad-CAM reveals *why* the error occurred — a process engineer can validate whether the model is attending to the correct physical region before deployment.

---

## References

1. Wang, J. et al. *"Mixed-type Wafer Defect Recognition with Multi-scale Information Fusion."* IEEE Transactions on Semiconductor Manufacturing, 2020.  
   Dataset: [kaggle.com/co1d7era/mixedtype-wafer-defect-datasets](https://www.kaggle.com/datasets/co1d7era/mixedtype-wafer-defect-datasets)

2. He, K. et al. *"Deep Residual Learning for Image Recognition."* CVPR, 2016.  
   [arxiv.org/abs/1512.03385](https://arxiv.org/abs/1512.03385)

3. Selvaraju, R.R. et al. *"Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization."* ICCV, 2017.  
   [arxiv.org/abs/1610.02391](https://arxiv.org/abs/1610.02391)

---

## Team Contributions

| Member | Contributions |
|--------|--------------|
| **Bevan Jebanesan Noble Anbunesan** | Project lead, proposal, EDA, data pipeline |
| **Manoj Mohanraj** | Baseline CNN architecture, PyTorch implementation, training loop |
| **Saravana Ruban Chermakani** | ResNet-18, Grad-CAM, evaluation metrics, results analysis |
| **All members** | Methodology design, dataset research, presentation |

---

*ECE Neural Networks · Spring 2026 · NC State University · Team 107*
