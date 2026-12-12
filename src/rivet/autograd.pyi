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

type _ParameterTree = (
    Tensor
    | None
    | str
    | bool
    | int
    | float
    | tuple[_ParameterTree, ...]
    | list[_ParameterTree]
    | dict[str, _ParameterTree]
)
type _BatchAxes = (
    int | None | tuple[_BatchAxes, ...] | list[_BatchAxes] | dict[str, _BatchAxes]
)

type _Container = (
    tuple[_ParameterTree, ...] | list[_ParameterTree] | dict[str, _ParameterTree]
)

@overload
def vjp[S](f: Callable[[Tensor], S], x: Tensor) -> tuple[S, Pullback[S, Tensor]]: ...
@overload
def vjp[S](
    f: Callable[..., S], x: Tensor, y: Tensor, /, *args: Tensor
) -> tuple[S, Pullback[S, tuple[Tensor, ...]]]: ...
@overload
def vjp[S](
    f: Callable[..., S], x: _Container, *args: _ParameterTree
) -> tuple[S, Pullback[S, _ParameterTree]]: ...
@overload
def vjp[S](
    f: Callable[..., S], x: Tensor, y: _Container, /, *args: _ParameterTree
) -> tuple[S, Pullback[S, tuple[_ParameterTree, ...]]]: ...
@overload
def grad[T: _Container](
    f: Callable[[T], Tensor],
    argnums: Literal[0] = 0,
    *,
    has_aux: Literal[False] = False,
) -> Callable[[T], _Container]: ...
@overload
def grad[T: _Container, A](
    f: Callable[[T], tuple[Tensor, A]],
    argnums: Literal[0] = 0,
    *,
    has_aux: Literal[True],
) -> Callable[[T], tuple[_Container, A]]: ...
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
def value_and_grad[T: _Container](
    f: Callable[[T], Tensor],
    argnums: Literal[0] = 0,
    *,
    has_aux: Literal[False] = False,
) -> Callable[[T], tuple[Tensor, _Container]]: ...
@overload
def value_and_grad[T: _Container, A](
    f: Callable[[T], tuple[Tensor, A]],
    argnums: Literal[0] = 0,
    *,
    has_aux: Literal[True],
) -> Callable[[T], tuple[tuple[Tensor, A], _Container]]: ...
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

class TreeSpec:
    @property
    def paths(self) -> tuple[str, ...]: ...
    @property
    def aliases(self) -> tuple[int, ...]: ...
    def unflatten(self, leaves: Sequence[Tensor]) -> _ParameterTree: ...

def tree_flatten(tree: _ParameterTree) -> tuple[list[Tensor], TreeSpec]: ...

class Linearization[R = Tensor]:
    def __call__(self, *tangents: _ParameterTree) -> R: ...

def linearize[R](
    f: Callable[..., R], *primals: _ParameterTree
) -> tuple[R, Linearization[R]]: ...
def jvp[R](
    f: Callable[..., R], primals: _ParameterTree, tangents: _ParameterTree
) -> tuple[R, R]: ...
@overload
def hvp(f: Callable[[Tensor], Tensor], primals: Tensor, tangents: Tensor) -> Tensor: ...
@overload
def hvp(
    f: Callable[..., Tensor], primals: _ParameterTree, tangents: _ParameterTree
) -> _ParameterTree: ...
def jacrev[**P](
    f: Callable[P, _ParameterTree],
    argnums: int | tuple[int, ...] = 0,
    *,
    chunk_size: int = 16,
) -> Callable[P, _ParameterTree]: ...
def jacfwd[**P](
    f: Callable[P, _ParameterTree],
    argnums: int | tuple[int, ...] = 0,
    *,
    chunk_size: int = 16,
) -> Callable[P, _ParameterTree]: ...
def hessian[**P](
    f: Callable[P, Tensor],
    argnums: int | tuple[int, ...] = 0,
    *,
    chunk_size: int = 16,
    max_bytes: int = 1073741824,
) -> Callable[P, _ParameterTree]: ...
def vmap[R, **P](
    f: Callable[P, R],
    in_axes: _BatchAxes = 0,
    out_axes: int | Sequence[int] = 0,
    *,
    randomness: Literal["error", "same", "different", "split"] = "error",
) -> Callable[P, R]: ...
