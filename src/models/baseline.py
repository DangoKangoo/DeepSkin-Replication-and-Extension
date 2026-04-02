"""Baseline model: DenseNet169 (replicating the DeepSkin paper)."""

import torch.nn as nn
from torchvision import models

from src.config import NUM_CLASSES, DROPOUT


def build_baseline_model(pretrained: bool = True, dropout: float = None) -> nn.Module:
    """DenseNet169 with custom classifier head for 7-class skin lesion classification.

    Matches the paper's approach: pretrained DenseNet169 with dropout and
    a fully connected layer for the 7 HAM10000 classes.
    """
    drop_rate = dropout if dropout is not None else DROPOUT
    weights = models.DenseNet169_Weights.DEFAULT if pretrained else None
    model = models.densenet169(weights=weights)

    # Replace classifier head
    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=drop_rate),
        nn.Linear(in_features, NUM_CLASSES),
    )

    return model
