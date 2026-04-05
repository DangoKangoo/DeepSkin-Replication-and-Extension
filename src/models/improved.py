"""Improved model: EfficientNet-B0 as architectural upgrade over DenseNet169.

This is the proposed improvement over the paper's baseline. EfficientNet-B0
uses compound scaling and built-in squeeze-and-excitation (SE) attention
blocks, giving a better accuracy/compute tradeoff with ~3x fewer parameters.
"""

import torch.nn as nn
from torchvision import models

from src.config import NUM_CLASSES, DROPOUT


def build_improved_model(pretrained: bool = True, dropout: float = None) -> nn.Module:
    """Build an EfficientNet-B0 with a custom classifier for 7-class classification.

    Why EfficientNet-B0 over DenseNet169:
        - ~5.3M params vs ~14.1M — significantly more parameter-efficient
        - Built-in SE attention blocks help the model focus on relevant features
        - Competitive ImageNet accuracy with lower compute cost

    Args:
        pretrained: If True, load ImageNet-pretrained weights for transfer learning.
        dropout: Dropout probability before the final linear layer.

    Returns:
        An EfficientNet-B0 nn.Module ready for training or inference.
    """
    drop_rate = dropout if dropout is not None else DROPOUT
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)

    # EfficientNet's default classifier is [Dropout, Linear(1280, 1000)].
    # We replace it entirely with our own Dropout + 7-class Linear layer.
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=drop_rate),
        nn.Linear(in_features, NUM_CLASSES),
    )

    return model
