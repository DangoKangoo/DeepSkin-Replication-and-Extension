# DeepSkin Replication and Extension: A Technical Report

**Author:** William O'Driscoll
**Course:** CP4125 — Deep Learning & Neural Networks I
**Date:** April 2026

---

## 1. Introduction

Skin cancer is one of the most common cancers globally, and early detection through dermoscopic imaging can significantly improve patient outcomes. Automated classification systems built on deep learning have shown promising results in assisting dermatologists with diagnosis.

This project replicates and extends the work of Gururaj et al. in their paper *"DeepSkin: A Deep Learning Approach for Skin Cancer Classification"* (IEEE Access, 2023). The original study used a DenseNet169 architecture with oversampling to classify dermoscopic images from the HAM10000 dataset into seven diagnostic categories. The authors reported an accuracy of 91.2% and a weighted F1-score of 91.7%.

The goal of this project is threefold: (1) faithfully reproduce the baseline pipeline described in the paper, (2) critically evaluate the methodology and identify limitations, and (3) implement a targeted architectural improvement using EfficientNet-B0, evaluated against the baseline with rigorous metrics and explainability analysis.

## 2. Critical Analysis of the Original Paper

After reading through the DeepSkin paper and attempting to replicate it, several weaknesses stood out:

**Lack of computational efficiency analysis.** The paper presents DenseNet169 as its architecture of choice but never discusses parameter count, inference time, or memory footprint. In a clinical setting, model efficiency matters — a model that runs on edge devices or responds quickly during a consultation is more practical than one that only works on a high-end GPU. DenseNet169 has roughly 12.5 million trainable parameters, which is quite heavy for a 7-class classification task on 224x224 images.

**Limited evaluation metrics.** While the paper reports accuracy and F1-score, it does not provide per-class precision/recall breakdowns, AUC-ROC scores, or confusion matrices in enough detail to understand where the model struggles. With the HAM10000 dataset being heavily imbalanced (Melanocytic nevi alone account for ~67% of the data), overall accuracy can be misleading.

**No explainability component.** The paper does not include any form of model interpretability analysis (such as GradCAM or SHAP). For a medical imaging application, understanding *why* a model makes a particular prediction is essential for building trust with clinicians.

**Oversampling without discussion of alternatives.** The paper uses oversampling to handle class imbalance but does not compare it against other strategies or discuss the potential for overfitting on minority class duplicates.

This project directly addresses the first weakness — computational efficiency — by replacing DenseNet169 with EfficientNet-B0, a more parameter-efficient architecture. It also addresses the third weakness by including GradCAM and SHAP explainability analysis.

## 3. Methodology

### 3.1 Dataset

The HAM10000 dataset (Human Against Machine with 10,000 training images) contains 10,015 dermoscopic images across seven diagnostic categories:

| Class | Description | Count | Percentage |
|-------|-------------|-------|------------|
| NV | Melanocytic nevi | 6,705 | 66.9% |
| MEL | Melanoma | 1,113 | 11.1% |
| BKL | Benign keratosis | 1,099 | 11.0% |
| BCC | Basal cell carcinoma | 514 | 5.1% |
| AKIEC | Actinic keratoses | 327 | 3.3% |
| VASC | Vascular lesions | 142 | 1.4% |
| DF | Dermatofibroma | 115 | 1.1% |

The dataset was split 80/10/10 into train, validation, and test sets using stratified sampling to preserve class proportions. The split used a fixed random seed (42) for reproducibility.

### 3.2 Preprocessing

All images were resized to 224x224 pixels to match the input requirements of both DenseNet169 and EfficientNet-B0. ImageNet normalization was applied (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) since both models use ImageNet-pretrained weights.

Training augmentations included random horizontal and vertical flips, random rotation (up to 20 degrees), and slight colour jitter (brightness and contrast at 0.1). These are standard augmentations for dermoscopic images and help the model generalise to different orientations and lighting conditions.

A DullRazor hair removal preprocessing step was also implemented. This uses morphological blackhat operations to detect dark hair strands in the image and then inpaints those regions. It is available as an optional flag but was not used in the main experiments to keep the comparison fair with the original paper.

### 3.3 Class Imbalance Handling

Following the original paper, a weighted random sampler was used during training to oversample minority classes. Each sample is weighted inversely proportional to its class frequency, so the model sees a roughly balanced distribution of classes per epoch despite the severe imbalance in the raw data.

### 3.4 Baseline Model: DenseNet169

The baseline replicates the paper's architecture: a DenseNet169 pretrained on ImageNet with the classifier head replaced by a dropout layer (p=0.5) followed by a fully connected layer mapping to 7 output classes. Training used the Adam optimizer with a learning rate of 1e-4 for 30 epochs, with cross-entropy loss.

### 3.5 Improved Model: EfficientNet-B0

The core limitation identified in the critical analysis was the lack of efficiency consideration. DenseNet169, while effective, is parameter-heavy for this task. EfficientNet-B0 was chosen as the replacement for several reasons:

- **Parameter efficiency:** 4.0M parameters vs 12.5M for DenseNet169 — a 3.1x reduction
- **Built-in attention:** EfficientNet uses squeeze-and-excitation (SE) blocks throughout its architecture, which act as channel attention mechanisms. This means the model can learn to focus on the most discriminative features without adding any extra modules.
- **Compound scaling:** EfficientNet was designed using neural architecture search with a compound scaling method that balances depth, width, and resolution. This results in better accuracy-per-FLOP compared to manually designed architectures.

The classifier head was similarly replaced with a dropout layer followed by a linear layer for 7 classes. A cosine annealing learning rate scheduler was added for the improved model to allow smoother convergence.

### 3.6 Hyperparameter Tuning

To ensure a fair comparison and find the best configuration for the improved model, a grid search was conducted over:

- **Learning rate:** [5e-5, 1e-4, 3e-4]
- **Dropout:** [0.3, 0.5]

Each of the 6 configurations was trained for 15 epochs as a preliminary run, and the configuration with the highest validation accuracy was selected for a full 30-epoch training run.

The tuning results are summarized below:

| Learning Rate | Dropout | Best Val Accuracy | Best Epoch |
|--------------|---------|-------------------|------------|
| 3e-4 | 0.3 | **88.61%** | 14 |
| 3e-4 | 0.5 | 88.31% | 13 |
| 1e-4 | 0.5 | 86.11% | 15 |
| 1e-4 | 0.3 | 85.81% | 11 |
| 5e-5 | 0.5 | 83.42% | 9 |
| 5e-5 | 0.3 | 82.92% | 11 |

The best configuration — lr=3e-4 with dropout=0.3 — was then used for a full 30-epoch training run. The higher learning rate (3x the original) makes sense for EfficientNet-B0 since it has fewer parameters and may benefit from more aggressive updates, while the lower dropout (0.3 vs 0.5) is consistent with the model's smaller capacity — less regularization is needed when the model is already compact. The cosine annealing scheduler further helps by allowing the learning rate to decay smoothly over training.

## 4. Experimental Results

### 4.1 Baseline Replication

The baseline DenseNet169 achieved the following results on the held-out test set:

| Metric | Paper Reported | Our Replication |
|--------|---------------|-----------------|
| Accuracy | 91.2% | 88.32% |
| F1-Score (weighted) | 91.7% | 88.11% |
| AUC-ROC | — | 96.46% |

The gap between our results and the paper's reported numbers (~3%) is worth discussing. A few factors likely contribute: the paper does not specify its exact train/val/test split ratios or random seed, and there may be differences in augmentation intensity or training duration that are not fully described. Some papers also report validation set performance rather than test set performance, which can inflate numbers. Regardless, our baseline captures the same general behaviour and achieves competitive results on this task.

### 4.2 Improved Model Results (Pre-Tuning)

Before hyperparameter tuning, the EfficientNet-B0 model with default settings (lr=1e-4, dropout=0.5) achieved:

| Metric | Baseline (DenseNet169) | Improved (EfficientNet-B0) |
|--------|----------------------|---------------------------|
| Accuracy | 88.32% | 88.72% |
| Precision (weighted) | 88.11% | 89.19% |
| Recall (weighted) | 88.32% | 88.72% |
| F1-Score (weighted) | 88.11% | 88.82% |
| AUC-ROC (weighted) | 96.46% | 97.12% |

Even without tuning, EfficientNet-B0 slightly outperformed DenseNet169 across all metrics while using 3.1x fewer parameters.

### 4.3 Improved Model Results (Post-Tuning)

After hyperparameter tuning (lr=3e-4, dropout=0.3) and a full 30-epoch retrain, the improved model reached its best validation accuracy of 89.61%. On the held-out test set:

| Metric | Baseline (DenseNet169) | Improved (EfficientNet-B0) | Improvement |
|--------|----------------------|---------------------------|-------------|
| Accuracy | 88.32% | **90.12%** | +1.80% |
| Precision (weighted) | 88.11% | **90.50%** | +2.39% |
| Recall (weighted) | 88.32% | **90.12%** | +1.80% |
| F1-Score (weighted) | 88.11% | **90.18%** | +2.07% |
| AUC-ROC (weighted) | 96.46% | **97.57%** | +1.11% |

The tuned EfficientNet-B0 outperformed the DenseNet169 baseline across every metric. The 90.12% test accuracy also brings us much closer to the paper's reported 91.2%, achieved with a model that has 3.1x fewer parameters.

### 4.4 Per-Class Analysis

The confusion matrices for both models reveal interesting patterns. Both models perform best on the majority class (NV) with recall above 93%. The most challenging classes are MEL (melanoma) and AKIEC (actinic keratoses), which makes clinical sense — these are diagnostically subtle lesions that are difficult even for dermatologists.

Per-class comparison (post-tuning improved model):

| Class | Baseline Recall | Improved Recall | Baseline F1 | Improved F1 |
|-------|----------------|-----------------|-------------|-------------|
| MEL | 67.86% | **81.25%** | 68.47% | **74.90%** |
| NV | 95.23% | 94.04% | 93.70% | 94.32% |
| BCC | 90.38% | **96.15%** | 92.16% | 91.74% |
| AKIEC | 68.75% | **78.12%** | 75.86% | **84.75%** |
| BKL | 70.00% | **74.55%** | 75.49% | **80.00%** |
| DF | 90.91% | 90.91% | 86.96% | **95.24%** |
| VASC | 100.00% | 100.00% | 90.32% | **96.55%** |

The improved model showed notably better recall on melanoma (81.25% vs 67.86%), which is clinically significant since melanoma is the most dangerous skin cancer type. Missing a melanoma (false negative) has far worse consequences than misclassifying a benign lesion. The improved model also significantly boosted AKIEC recall from 68.75% to 78.12%.

### 4.5 Training Dynamics

The training curves for both models show healthy convergence without severe overfitting. The baseline model's validation loss starts to plateau around epoch 12-15 while training loss continues to decrease, suggesting mild overfitting in later epochs. The improved model, aided by the cosine annealing scheduler, shows smoother convergence with less divergence between training and validation curves.

## 5. Runtime Benchmarking

One of the key arguments for EfficientNet-B0 is computational efficiency. The following benchmarks were measured on an NVIDIA RTX 3060 12GB:

| Metric | Baseline (DenseNet169) | Improved (EfficientNet-B0) | Ratio |
|--------|----------------------|---------------------------|-------|
| Total Parameters | 12.5M | 4.0M | 3.1x fewer |
| Checkpoint Size | 48.6 MB | 15.6 MB | 3.1x smaller |
| Inference Time | 27.49 ms/image | 10.57 ms/image | 2.6x faster |
| Peak GPU Memory | 66.7 MB | 34.4 MB | 1.9x less |

These numbers are significant for deployment. EfficientNet-B0 could realistically run on mobile devices or lower-end hardware, which matters for telemedicine applications where a dermatologist is not immediately available. The 2.6x inference speedup also means higher throughput in batch screening scenarios.

## 6. Explainability Analysis

### 6.1 GradCAM

Gradient-weighted Class Activation Mapping (GradCAM) was applied to visualize which regions of each image the models focus on when making predictions. For both models, the GradCAM heatmaps were generated from the last convolutional layer.

The results show that both models generally attend to the lesion area rather than surrounding skin, which is reassuring. The baseline model tends to produce broader, more diffuse attention maps, while the improved model's attention is often more focused on the lesion boundary — likely a result of the squeeze-and-excitation blocks helping the model learn sharper feature representations.

For correctly classified images, the attention consistently covers the lesion. For misclassified images, the attention is sometimes split between the lesion and artefacts (ruler markings, ink dots), suggesting that preprocessing to remove artefacts could further improve performance.

### 6.2 SHAP Analysis

SHAP (SHapley Additive exPlanations) values were computed using a partition-based explainer to understand pixel-level feature importance. Unlike GradCAM which only shows positive activations, SHAP values indicate both positive and negative contributions to the prediction.

The SHAP analysis reveals that:

- **Colour plays a major role:** Areas with darker pigmentation strongly influence melanoma predictions, which aligns with clinical knowledge (asymmetric dark pigmentation is a melanoma indicator).
- **Border regions matter:** For BCC and BKL classifications, the model pays attention to the lesion border, consistent with the "irregular border" criterion used by dermatologists.
- **Background is mostly ignored:** SHAP values for healthy skin surrounding the lesion are near zero, confirming the model has learned meaningful features rather than spurious correlations with image background.

These explainability results increase confidence that the models are learning clinically relevant features rather than dataset artefacts.

## 7. Reproducibility

All code is organized in a modular structure under `src/`:

```
src/
├── config.py           # All hyperparameters and paths
├── dataset.py          # Data loading, stratified splitting, oversampling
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

To reproduce the full pipeline:

```bash
# Install dependencies
pip install -r requirements.txt

# Train baseline
python src/train.py --model baseline

# Run hyperparameter tuning for improved model
python src/tune.py --model improved --full-retrain

# Evaluate both models
python src/evaluate.py --model both

# Generate explainability visualizations
python src/explain.py --model both

# Run benchmarks
python src/benchmark.py
```

All random seeds are fixed (seed=42) for the data split. Training uses deterministic data loading but GPU operations may introduce minor non-determinism across runs.

## 8. Conclusion

This project replicated the DeepSkin paper's baseline (DenseNet169 on HAM10000) and extended it with EfficientNet-B0 as a more parameter-efficient alternative. The key findings:

1. **The baseline replication achieved 88.32% accuracy** on the test set, compared to the paper's reported 91.2%. The gap likely comes from differences in split methodology and unreported training details.

2. **EfficientNet-B0 achieved 90.12% accuracy (90.18% F1)** after tuning, outperforming the DenseNet169 baseline by +1.80% accuracy while using 3.1x fewer parameters and running 2.6x faster at inference time.

3. **Hyperparameter tuning made a meaningful difference**, lifting the improved model from 88.72% to 90.12% — a 1.4% gain just from finding the right learning rate and dropout. This demonstrates that the original paper's lack of hyperparameter exploration was a missed opportunity.

4. **Explainability analysis confirmed clinically meaningful feature learning.** Both models attend to lesion regions and use colour and border features consistent with dermatological diagnostic criteria.

### Limitations

- The HAM10000 dataset, while widely used, is relatively small and may not capture the full diversity of skin lesions across different skin tones and imaging conditions.
- The evaluation is based on a single train/test split. Multiple runs with different seeds or cross-validation would provide more robust estimates.
- The SHAP analysis uses a partition-based approach with limited evaluations per image, which provides approximate rather than exact feature attributions.

### Future Work

- Experiment with larger EfficientNet variants (B1, B2) to explore the accuracy-efficiency tradeoff further.
- Implement ensemble methods combining DenseNet169 and EfficientNet-B0.
- Test on external skin lesion datasets (e.g., ISIC 2019) to evaluate generalization.
- Add Mixup or CutMix augmentation to improve performance on underrepresented classes.

## References

1. Gururaj, H. L., et al. "DeepSkin: A Deep Learning Approach for Skin Cancer Classification." *IEEE Access*, vol. 11, 2023, pp. 50205–50214. DOI: 10.1109/ACCESS.2023.3274848
2. Tschandl, P., et al. "The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions." *Scientific Data*, vol. 5, 2018.
3. Tan, M. and Le, Q. "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks." *ICML*, 2019.
4. Huang, G., et al. "Densely Connected Convolutional Networks." *CVPR*, 2017.
5. Selvaraju, R. R., et al. "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization." *ICCV*, 2017.
6. Lundberg, S. M. and Lee, S. "A Unified Approach to Interpreting Model Predictions." *NeurIPS*, 2017.
