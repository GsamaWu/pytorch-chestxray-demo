import torch.nn as nn
from torchvision import models


def build_model(num_classes: int = 1, pretrained: bool = True) -> nn.Module:
    """
    Binary classification: output logits (shape [N, 1]).
    """
    m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
    in_dim = m.fc.in_features
    m.fc = nn.Linear(in_dim, num_classes)
    return m