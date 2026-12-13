from collections.abc import Sequence
from typing import ClassVar, Literal, Self

from .._tensor import RandomKey, Tensor
from . import optim as optim

type Reduction = Literal["none", "sum", "mean"]

class _Stateful:
    @property
    def training(self) -> bool: ...
    def train(self, mode: bool = True) -> Self: ...
    def eval(self) -> Self: ...
    def named_parameters(self) -> dict[str, Tensor]: ...
    def named_buffers(self) -> dict[str, Tensor]: ...
    def state_dict(self) -> dict[str, Tensor]: ...
    def load_state_dict(
        self, state: dict[str, Tensor], strict: bool = True
    ) -> tuple[list[str], list[str]]: ...

class Linear(_Stateful):
    weight: Tensor
    bias: Tensor | None
    def __init__(
        self,
        in_features: int,
        out_features: int,
        key: RandomKey,
        *,
        bias: bool = True,
        dtype: str = "float32",
        device: str = "cpu",
    ) -> None: ...
    def forward(self, input: Tensor) -> Tensor: ...
    def __call__(self, input: Tensor) -> Tensor: ...

class Embedding(_Stateful):
    weight: Tensor
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        key: RandomKey,
        *,
        dtype: str = "float32",
        device: str = "cpu",
    ) -> None: ...
    def forward(self, input: Tensor) -> Tensor: ...
    def __call__(self, input: Tensor) -> Tensor: ...

class LayerNorm(_Stateful):
    weight: Tensor | None
    bias: Tensor | None
    def __init__(
        self,
        normalized_shape: Sequence[int],
        *,
        eps: float = 1e-5,
        affine: bool = True,
        dtype: str = "float32",
        device: str = "cpu",
    ) -> None: ...
    def forward(self, input: Tensor) -> Tensor: ...
    def __call__(self, input: Tensor) -> Tensor: ...

class Activation:
    Relu: ClassVar[Activation]
    Gelu: ClassVar[Activation]
    Silu: ClassVar[Activation]
    Tanh: ClassVar[Activation]
    Sigmoid: ClassVar[Activation]
    def forward(self, input: Tensor) -> Tensor: ...
    def __call__(self, input: Tensor) -> Tensor: ...

class Dropout(_Stateful):
    def __init__(self, p: float) -> None: ...
    def forward_t(self, input: Tensor, training: bool, key: RandomKey) -> Tensor: ...
    def forward(self, input: Tensor, key: RandomKey) -> Tensor: ...
    def __call__(
        self, input: Tensor, training: bool | None = None, key: RandomKey | None = None
    ) -> Tensor: ...

type _SpatialSize = int | Sequence[int]

class _UnaryLayer(_Stateful):
    def forward(self, input: Tensor) -> Tensor: ...
    def __call__(self, input: Tensor) -> Tensor: ...

class _Convolution(_UnaryLayer):
    weight: Tensor
    bias: Tensor | None
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: _SpatialSize,
        key: RandomKey,
        *,
        stride: _SpatialSize | None = None,
        padding: _SpatialSize | None = None,
        dilation: _SpatialSize | None = None,
        groups: int = 1,
        bias: bool = True,
        output_padding: _SpatialSize | None = None,
        channels_last: bool = False,
        dtype: str = "float32",
        device: str = "cpu",
    ) -> None: ...

class Conv1d(_Convolution): ...
class Conv2d(_Convolution): ...
class Conv3d(_Convolution): ...
class ConvTranspose1d(_Convolution): ...
class ConvTranspose2d(_Convolution): ...
class ConvTranspose3d(_Convolution): ...

class MaxPool2d(_UnaryLayer):
    def __init__(
        self,
        kernel_size: _SpatialSize,
        *,
        stride: _SpatialSize | None = None,
        padding: _SpatialSize | None = None,
        channels_last: bool = False,
    ) -> None: ...

class AvgPool2d(_UnaryLayer):
    def __init__(
        self,
        kernel_size: _SpatialSize,
        *,
        stride: _SpatialSize | None = None,
        padding: _SpatialSize | None = None,
        count_include_pad: bool = True,
        channels_last: bool = False,
    ) -> None: ...

class _AdaptivePool(_UnaryLayer):
    def __init__(
        self, output_size: _SpatialSize, *, channels_last: bool = False
    ) -> None: ...

class AdaptiveAvgPool2d(_AdaptivePool): ...
class AdaptiveMaxPool2d(_AdaptivePool): ...

class BatchNorm2d(_UnaryLayer):
    weight: Tensor | None
    bias: Tensor | None
    def __init__(
        self,
        channels: int,
        *,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
        channels_last: bool = False,
        dtype: str = "float32",
        device: str = "cpu",
    ) -> None: ...
    def forward_with_mode(self, input: Tensor, training: bool) -> Tensor: ...

class Flatten(_UnaryLayer):
    def __init__(self, start_dim: int = 1, end_dim: int = -1) -> None: ...

class Residual(_Stateful):
    def __init__(
        self, branch: Sequential, shortcut: Sequential | None = None
    ) -> None: ...
    def forward(self, input: Tensor, key: RandomKey) -> Tensor: ...
    def forward_t(self, input: Tensor, training: bool, key: RandomKey) -> Tensor: ...
    def __call__(self, input: Tensor, key: RandomKey) -> Tensor: ...

class Sequential(_Stateful):
    def __init__(self) -> None: ...
    def add(
        self,
        name: str,
        layer: Linear
        | Embedding
        | LayerNorm
        | Activation
        | Dropout
        | Sequential
        | Residual
        | _UnaryLayer,
    ) -> None: ...
    def register_buffer(self, name: str, value: Tensor) -> None: ...
    def forward(self, input: Tensor, key: RandomKey) -> Tensor: ...
    def forward_t(self, input: Tensor, training: bool, key: RandomKey) -> Tensor: ...
    def __call__(self, input: Tensor, key: RandomKey) -> Tensor: ...

def linear(input: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor: ...
def mse_loss(
    input: Tensor, target: Tensor, reduction: Reduction = "mean"
) -> Tensor: ...
def cross_entropy(
    logits: Tensor, target: Tensor, reduction: Reduction = "mean"
) -> Tensor: ...
def l1_loss(input: Tensor, target: Tensor, reduction: Reduction = "mean") -> Tensor: ...
def resnet18(
    classes: int, key: RandomKey, *, dtype: str = "float32", device: str = "cpu"
) -> Sequential: ...
