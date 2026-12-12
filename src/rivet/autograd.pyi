from collections.abc import Callable, Sequence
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

class Gradients:
    def __init__(self) -> None: ...
    def get(self, input: Tensor) -> Tensor | None: ...
    def remove(self, input: Tensor) -> Tensor | None: ...
    def contains(self, input: Tensor) -> bool: ...
    def __contains__(self, input: Tensor) -> bool: ...
    def accumulate(self, input: Tensor, gradient: Tensor) -> None: ...
    def clear(self) -> None: ...
    def len(self) -> int: ...
    def __len__(self) -> int: ...
    def is_empty(self) -> bool: ...

type _Tensors = Tensor | Sequence[Tensor]
type _Seeds = Tensor | Sequence[Tensor | None] | None

def gradients(
    outputs: _Tensors,
    inputs: _Tensors,
    seeds: _Seeds = None,
    *,
    unused: Literal["error", "none", "zero"] = "error",
) -> tuple[Tensor | None, ...]: ...
def backward_many(outputs: _Tensors, seeds: _Seeds = None) -> None: ...

class Pullback[S = Tensor, R = Tensor]:
    def __call__(self, seed: S) -> R: ...
    def apply_scalar(self) -> R: ...
    def batched(self, seeds: S, *, chunk_size: int | None = None) -> R: ...

@overload
def vjp[S](f: Callable[[Tensor], S], x: Tensor) -> tuple[S, Pullback[S, Tensor]]: ...
@overload
def vjp[S](
    f: Callable[..., S], x: Tensor, y: Tensor, /, *args: Tensor
) -> tuple[S, Pullback[S, tuple[Tensor, ...]]]: ...
@overload
def grad[**P](
    f: Callable[P, Tensor], argnums: int = 0, *, has_aux: Literal[False] = False
) -> Callable[P, Tensor]: ...
@overload
def grad[**P](
    f: Callable[P, Tensor], argnums: tuple[int, ...], *, has_aux: Literal[False] = False
) -> Callable[P, tuple[Tensor, ...]]: ...
@overload
def grad[A, **P](
    f: Callable[P, tuple[Tensor, A]], argnums: int = 0, *, has_aux: Literal[True]
) -> Callable[P, tuple[Tensor, A]]: ...
@overload
def grad[A, **P](
    f: Callable[P, tuple[Tensor, A]],
    argnums: tuple[int, ...],
    *,
    has_aux: Literal[True],
) -> Callable[P, tuple[tuple[Tensor, ...], A]]: ...
@overload
def value_and_grad[**P](
    f: Callable[P, Tensor], argnums: int = 0, *, has_aux: Literal[False] = False
) -> Callable[P, tuple[Tensor, Tensor]]: ...
@overload
def value_and_grad[**P](
    f: Callable[P, Tensor], argnums: tuple[int, ...], *, has_aux: Literal[False] = False
) -> Callable[P, tuple[Tensor, tuple[Tensor, ...]]]: ...
@overload
def value_and_grad[A, **P](
    f: Callable[P, tuple[Tensor, A]], argnums: int = 0, *, has_aux: Literal[True]
) -> Callable[P, tuple[tuple[Tensor, A], Tensor]]: ...
@overload
def value_and_grad[A, **P](
    f: Callable[P, tuple[Tensor, A]],
    argnums: tuple[int, ...],
    *,
    has_aux: Literal[True],
) -> Callable[P, tuple[tuple[Tensor, A], tuple[Tensor, ...]]]: ...
