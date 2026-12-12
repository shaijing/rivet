from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Literal

from ._tensor import Tensor

class AutogradError(RuntimeError):
    kind: Literal[
        "NoGraph",
        "InvalidLeaf",
        "SeedMismatch",
        "BackwardUnsupported",
        "HigherOrderUnsupported",
        "LockPoisoned",
    ]
    op: str
    dtype: str
    reason: str

def is_grad_enabled() -> bool: ...
def no_grad() -> AbstractContextManager[None]: ...
def enable_grad() -> AbstractContextManager[None]: ...

class Pullback:
    def __call__(self, seed: Tensor) -> Tensor: ...
    def apply_scalar(self) -> Tensor: ...

def vjp(f: Callable[[Tensor], Tensor], x: Tensor) -> tuple[Tensor, Pullback]: ...
def grad(f: Callable[[Tensor], Tensor]) -> Callable[[Tensor], Tensor]: ...
def value_and_grad(
    f: Callable[[Tensor], Tensor],
) -> Callable[[Tensor], tuple[Tensor, Tensor]]: ...
