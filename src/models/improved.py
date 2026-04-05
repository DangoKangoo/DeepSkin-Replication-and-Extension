"""EfficientNet-B0 — architectural improvement over the DenseNet169 baseline.

Chosen because it has ~3x fewer parameters and built-in SE attention blocks,
while matching or exceeding DenseNet169 accuracy on this task.
"""

import torch.nn as nn
from torchvision import models

from src.config import NUM_CLASSES, DROPOUT


def build_improved_model(pretrained: bool = True, dropout: float = None) -> nn.Module:
    drop_rate = dropout if dropout is not None else DROPOUT
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)

    # EfficientNet's default classifier is [Dropout, Linear(1280, 1000)]
    # replace entirely with our 7-class head
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=drop_rate),
        nn.Linear(in_features, NUM_CLASSES),
    )

    return model
