# DeepSkin: Replication and Extension

**CP4125 — Deep Learning & Neural Networks I — Final Project**
**Author:** William O'Driscoll

## Paper

**DeepSkin: A Deep Learning Approach for Skin Cancer Classification**
Gururaj et al., IEEE Access, 2023. DOI: 10.1109/ACCESS.2023.3274848

## Overview

This project replicates the DeepSkin paper's baseline (DenseNet169 on HAM10000) and extends it with EfficientNet-B0 — a more parameter-efficient architecture. Includes hyperparameter tuning, runtime benchmarking, and explainability analysis (GradCAM + SHAP).

**Key results:**

| Model | Accuracy | F1 (weighted) | AUC-ROC | Params |
|-------|----------|---------------|---------|--------|
| Baseline (DenseNet169) | 88.32% | 88.11% | 96.46% | 12.5M |
| Improved (EfficientNet-B0) | **90.12%** | **90.18%** | **97.57%** | 4.0M |

## Dataset

[HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) — 10,015 dermoscopic images across 7 skin lesion classes.

Download and place images in `data/images/` and labels in `data/labels.csv`.

## Setup

```bash
pip install -r requirements.txt
```

Tested with Python 3.13, PyTorch 2.6, CUDA 12.4 on an NVIDIA RTX 3060 12GB.

## Project Structure

```
src/
├── config.py           # Hyperparameters and paths
├── dataset.py          # Data loading, splits, oversampling
├── preprocessing.py    # DullRazor hair removal, image transforms
├── models/
│   ├── baseline.py     # DenseNet169 (paper replication)
│   └── improved.py     # EfficientNet-B0 (improvement)
├── train.py            # Training loop with CLI args
├── tune.py             # Hyperparameter grid search
├── evaluate.py         # Metrics, confusion matrix, training curves
├── explain.py          # GradCAM + SHAP explainability
└── benchmark.py        # Runtime performance comparison
```

## Reproduction

```bash
# 1. Train baseline (DenseNet169)
python src/train.py --model baseline

# 2. Hyperparameter tuning + retrain improved model
python src/tune.py --model improved --full-retrain

# 3. Evaluate both models (metrics, confusion matrix, training curves)
python src/evaluate.py --model both

# 4. Generate explainability visualizations (GradCAM + SHAP)
python src/explain.py --model both

# 5. Runtime benchmarks (params, inference speed, memory)
python src/benchmark.py
```

### Optional flags

```bash
# Train with custom hyperparameters
python src/train.py --model improved --lr 3e-4 --dropout 0.3 --epochs 30

# Apply DullRazor hair removal preprocessing
python src/train.py --model baseline --dull-razor
```

## Outputs

- `outputs/models/` — Saved model weights (`.pth`)
- `outputs/logs/` — Training history, tuning results, benchmark data (`.json`)
- `outputs/figures/` — Confusion matrices, training curves, GradCAM, SHAP (`.png`)
- `report/` — Technical report
