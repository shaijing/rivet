from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Literal, overload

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
@overload
def grad[**P](f: Callable[P, Tensor], argnums: int = 0) -> Callable[P, Tensor]: ...
@overload
def grad[**P](
    f: Callable[P, Tensor], argnums: tuple[int, ...]
) -> Callable[P, tuple[Tensor, ...]]: ...
@overload
def value_and_grad[**P](
    f: Callable[P, Tensor], argnums: int = 0
) -> Callable[P, tuple[Tensor, Tensor]]: ...
@overload
def value_and_grad[**P](
    f: Callable[P, Tensor], argnums: tuple[int, ...]
) -> Callable[P, tuple[Tensor, tuple[Tensor, ...]]]: ...
