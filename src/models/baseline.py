"""Baseline model: DenseNet169 (replicating the DeepSkin paper).

This is the faithful reproduction of the original paper's architecture.
DenseNet169 is loaded with ImageNet-pretrained weights, and only the
final classifier head is replaced to output 7 skin lesion classes.
"""

import torch.nn as nn
from torchvision import models

from src.config import NUM_CLASSES, DROPOUT


def build_baseline_model(pretrained: bool = True, dropout: float = None) -> nn.Module:
    """Build a DenseNet169 with a custom classifier head for 7-class classification.

    Args:
        pretrained: If True, load ImageNet-pretrained weights for transfer learning.
        dropout: Dropout probability before the final linear layer.
                 Defaults to the value in config.py if not specified.

    Returns:
        A DenseNet169 nn.Module ready for training or inference.
    """
    drop_rate = dropout if dropout is not None else DROPOUT
    weights = models.DenseNet169_Weights.DEFAULT if pretrained else None
    model = models.densenet169(weights=weights)

    # Replace the default 1000-class ImageNet head with our 7-class head.
    # DenseNet169's classifier is a single Linear layer — we swap it for
    # Dropout + Linear to reduce overfitting on the small HAM10000 dataset.
    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=drop_rate),
        nn.Linear(in_features, NUM_CLASSES),
    )

    return model
