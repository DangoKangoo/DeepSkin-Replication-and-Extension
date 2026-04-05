"""DenseNet169 baseline — replicating the DeepSkin paper architecture."""

import torch.nn as nn
from torchvision import models

from src.config import NUM_CLASSES, DROPOUT


def build_baseline_model(pretrained: bool = True, dropout: float = None) -> nn.Module:
    drop_rate = dropout if dropout is not None else DROPOUT
    weights = models.DenseNet169_Weights.DEFAULT if pretrained else None
    model = models.densenet169(weights=weights)

    # replace ImageNet head with 7-class classifier
    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=drop_rate),
        nn.Linear(in_features, NUM_CLASSES),
    )

    return model
