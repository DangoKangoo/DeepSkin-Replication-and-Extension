"""Improved model: EfficientNet-B0 as architectural upgrade over DenseNet169."""

import torch.nn as nn
from torchvision import models

from src.config import NUM_CLASSES, DROPOUT


def build_improved_model(pretrained: bool = True, dropout: float = None) -> nn.Module:
    """EfficientNet-B0 with custom classifier for 7-class skin lesion classification.

    Chosen as improvement because:
    - More parameter-efficient than DenseNet169 (5.3M vs 14.1M params)
    - Built-in squeeze-and-excitation attention blocks
    - Better accuracy/compute tradeoff on ImageNet
    """
    drop_rate = dropout if dropout is not None else DROPOUT
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)

    # Replace classifier head
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=drop_rate),
        nn.Linear(in_features, NUM_CLASSES),
    )

    return model
