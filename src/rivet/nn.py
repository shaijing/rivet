"""Trainable layers and losses backed by Rivet's Rust implementation.

Sequential owns copies of the layer objects added to it. The copies initially
share tensor handles. Loading state replaces the target slots with independent
tensors and preserves whether each destination parameter requires gradients.
Fetch parameters again after loading to get the new autograd leaves.
"""

from ._rivet import _nn

Activation = _nn.Activation
AdaptiveAvgPool2d = _nn.AdaptiveAvgPool2d
AdaptiveMaxPool2d = _nn.AdaptiveMaxPool2d
AvgPool2d = _nn.AvgPool2d
Conv1d = _nn.Conv1d
Conv2d = _nn.Conv2d
ConvTranspose1d = _nn.ConvTranspose1d
ConvTranspose2d = _nn.ConvTranspose2d
Dropout = _nn.Dropout
Embedding = _nn.Embedding
LayerNorm = _nn.LayerNorm
Linear = _nn.Linear
MaxPool2d = _nn.MaxPool2d
Sequential = _nn.Sequential
cross_entropy = _nn.cross_entropy
l1_loss = _nn.l1_loss
linear = _nn.linear
mse_loss = _nn.mse_loss

__all__ = [
    "Activation",
    "AdaptiveAvgPool2d",
    "AdaptiveMaxPool2d",
    "AvgPool2d",
    "Conv1d",
    "Conv2d",
    "ConvTranspose1d",
    "ConvTranspose2d",
    "Dropout",
    "Embedding",
    "LayerNorm",
    "Linear",
    "MaxPool2d",
    "Sequential",
    "cross_entropy",
    "l1_loss",
    "linear",
    "mse_loss",
]
