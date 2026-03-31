# DeepSkin: Replication and Extension

CP4125 – Deep Learning & Neural Networks I — Final Project

## Paper
**DeepSkin: A Deep Learning Approach for Skin Cancer Classification**
Gururaj et al., IEEE Access, 2023. DOI: 10.1109/ACCESS.2023.3274848

## Overview
This project replicates the DeepSkin paper's baseline (DenseNet169 on HAM10000) and extends it with an architectural improvement (EfficientNet-B0), full evaluation metrics, and explainability analysis (GradCAM + SHAP).

## Dataset
[HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) — 10,015 dermoscopic images across 7 skin lesion classes.

Download and place in `data/`.

## Setup
```bash
pip install -r requirements.txt
```

## Project Structure
```
src/
├── config.py           # Hyperparameters and paths
├── dataset.py          # Data loading, splits, sampling
├── preprocessing.py    # Dull razor, transforms
├── models/
│   ├── baseline.py     # DenseNet169 (paper replication)
│   └── improved.py     # EfficientNet-B0 (improvement)
├── train.py            # Training loop
├── evaluate.py         # Metrics and visualization
└── explain.py          # GradCAM + SHAP
```

## Usage
```bash
python src/train.py --model baseline
python src/train.py --model improved
python src/evaluate.py
python src/explain.py
```
