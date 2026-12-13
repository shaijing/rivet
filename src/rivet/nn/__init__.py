"""Trainable layers and losses backed by Rivet's Rust implementation.

Sequential owns copies of the layer objects added to it. The copies initially
share tensor handles. Loading state replaces the target slots with independent
tensors and preserves whether each destination parameter requires gradients.
Fetch parameters again after loading to get the new autograd leaves.
"""

from .._rivet import _nn
from . import optim as optim

Activation = _nn.Activation
AdaptiveAvgPool2d = _nn.AdaptiveAvgPool2d
AdaptiveMaxPool2d = _nn.AdaptiveMaxPool2d
AvgPool2d = _nn.AvgPool2d
BatchNorm2d = _nn.BatchNorm2d
Conv1d = _nn.Conv1d
Conv2d = _nn.Conv2d
Conv3d = _nn.Conv3d
ConvTranspose1d = _nn.ConvTranspose1d
ConvTranspose2d = _nn.ConvTranspose2d
ConvTranspose3d = _nn.ConvTranspose3d
Dropout = _nn.Dropout
Embedding = _nn.Embedding
Flatten = _nn.Flatten
LayerNorm = _nn.LayerNorm
Linear = _nn.Linear
MaxPool2d = _nn.MaxPool2d
Residual = _nn.Residual
Sequential = _nn.Sequential
cross_entropy = _nn.cross_entropy
l1_loss = _nn.l1_loss
linear = _nn.linear
mse_loss = _nn.mse_loss
resnet18 = _nn.resnet18

__all__ = [
    "Activation",
    "AdaptiveAvgPool2d",
    "AdaptiveMaxPool2d",
    "AvgPool2d",
    "BatchNorm2d",
    "Conv1d",
    "Conv2d",
    "Conv3d",
    "ConvTranspose1d",
    "ConvTranspose2d",
    "ConvTranspose3d",
    "Dropout",
    "Embedding",
    "Flatten",
    "LayerNorm",
    "Linear",
    "MaxPool2d",
    "Residual",
    "Sequential",
    "cross_entropy",
    "l1_loss",
    "linear",
    "mse_loss",
    "optim",
    "resnet18",
]
