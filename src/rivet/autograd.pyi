from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from typing import ClassVar, Literal, overload

from ._tensor import Tensor

class AutogradError(RuntimeError):
    kind: Literal[
        "NoGraph",
        "InvalidLeaf",
        "SeedMismatch",
        "BackwardUnsupported",
        "HigherOrderUnsupported",
        "LockPoisoned",
        "Anomaly",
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
def vjp[S](
    f: Callable[[Tensor], S], x: Tensor, *, has_aux: Literal[False] = False
) -> tuple[S, Pullback[S, Tensor]]: ...
@overload
def vjp[S](
    f: Callable[..., S],
    x: Tensor,
    y: Tensor,
    /,
    *args: Tensor,
    has_aux: Literal[False] = False,
) -> tuple[S, Pullback[S, tuple[Tensor, ...]]]: ...
@overload
def vjp[S](
    f: Callable[..., S],
    x: _Container,
    *args: _ParameterTree,
    has_aux: Literal[False] = False,
) -> tuple[S, Pullback[S, _ParameterTree]]: ...
@overload
def vjp[S](
    f: Callable[..., S],
    x: Tensor,
    y: _Container,
    /,
    *args: _ParameterTree,
    has_aux: Literal[False] = False,
) -> tuple[S, Pullback[S, tuple[_ParameterTree, ...]]]: ...
@overload
def vjp[S, A](
    f: Callable[[Tensor], tuple[S, A]], x: Tensor, *, has_aux: Literal[True]
) -> tuple[S, Pullback[S, Tensor], A]: ...
@overload
def vjp[S, A](
    f: Callable[..., tuple[S, A]],
    x: Tensor,
    y: Tensor,
    /,
    *args: Tensor,
    has_aux: Literal[True],
) -> tuple[S, Pullback[S, tuple[Tensor, ...]], A]: ...
@overload
def vjp[S, A](
    f: Callable[..., tuple[S, A]],
    x: _Container,
    *args: _ParameterTree,
    has_aux: Literal[True],
) -> tuple[S, Pullback[S, _ParameterTree], A]: ...
@overload
def vjp[S, A](
    f: Callable[..., tuple[S, A]],
    x: Tensor,
    y: _Container,
    /,
    *args: _ParameterTree,
    has_aux: Literal[True],
) -> tuple[S, Pullback[S, tuple[_ParameterTree, ...]], A]: ...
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

class JvpStats:
    @property
    def direct(self) -> int: ...
    @property
    def local_transposes(self) -> list[str]: ...
    @property
    def basis_rows(self) -> int: ...

class Tangent:
    Zero: ClassVar[Tangent]
    NoTangent: ClassVar[Tangent]
    Unused: ClassVar[Tangent]

type _TangentTree = (
    Tensor
    | Tangent
    | None
    | tuple[_TangentTree, ...]
    | list[_TangentTree]
    | dict[str, _TangentTree]
)

class SymbolicLinearization:
    def __call__(self, *directions: _TangentTree) -> _TangentTree: ...
    def transpose(self, cotangent: _TangentTree) -> tuple[_TangentTree, ...]: ...

def linearize_symbolic[R](
    f: Callable[..., R], *primals: _ParameterTree
) -> tuple[R, SymbolicLinearization]: ...
def jvp_symbolic[R](
    f: Callable[..., R], primals: _ParameterTree, tangents: _TangentTree
) -> tuple[R, _TangentTree]: ...

class Linearization[R = Tensor]:
    def apply_with_stats(self, *tangents: _ParameterTree) -> tuple[R, JvpStats]: ...
    def __call__(self, *tangents: _ParameterTree) -> R: ...
    def transpose(self, cotangent: R) -> tuple[_ParameterTree, ...]: ...

def linear_transpose[R](
    f: Callable[..., R], *primals: _ParameterTree
) -> Callable[[R], tuple[_ParameterTree, ...]]: ...
@overload
def linearize[R](
    f: Callable[..., R], *primals: _ParameterTree, has_aux: Literal[False] = False
) -> tuple[R, Linearization[R]]: ...
@overload
def linearize[R, A](
    f: Callable[..., tuple[R, A]], *primals: _ParameterTree, has_aux: Literal[True]
) -> tuple[R, Linearization[R], A]: ...
def jacobian_operator[R](
    f: Callable[..., R], *primals: _ParameterTree
) -> Linearization[R]: ...
@overload
def hessian_operator(
    f: Callable[[Tensor], Tensor], x: Tensor, /
) -> Linearization[Tensor]: ...
@overload
def hessian_operator(
    f: Callable[..., Tensor], x: _Container, /
) -> Linearization[_Container]: ...
@overload
def hessian_operator(
    f: Callable[..., Tensor],
    x: _ParameterTree,
    y: _ParameterTree,
    /,
    *args: _ParameterTree,
) -> Linearization[tuple[_ParameterTree, ...]]: ...
def directional_derivative[R](
    f: Callable[..., R],
    primals: _ParameterTree,
    direction: _ParameterTree,
    /,
    *directions: _ParameterTree,
) -> R: ...
@overload
def jvp[R](
    f: Callable[..., R],
    primals: _ParameterTree,
    tangents: _ParameterTree,
    *,
    has_aux: Literal[False] = False,
) -> tuple[R, R]: ...
@overload
def jvp[R, A](
    f: Callable[..., tuple[R, A]],
    primals: _ParameterTree,
    tangents: _ParameterTree,
    *,
    has_aux: Literal[True],
) -> tuple[R, R, A]: ...
@overload
def hvp(
    f: Callable[[Tensor], Tensor],
    primals: Tensor,
    tangents: Tensor,
    *,
    has_aux: Literal[False] = False,
) -> Tensor: ...
@overload
def hvp(
    f: Callable[..., Tensor],
    primals: _ParameterTree,
    tangents: _ParameterTree,
    *,
    has_aux: Literal[False] = False,
) -> _ParameterTree: ...
@overload
def hvp[A](
    f: Callable[[Tensor], tuple[Tensor, A]],
    primals: Tensor,
    tangents: Tensor,
    *,
    has_aux: Literal[True],
) -> tuple[Tensor, A]: ...
@overload
def hvp[A](
    f: Callable[..., tuple[Tensor, A]],
    primals: _ParameterTree,
    tangents: _ParameterTree,
    *,
    has_aux: Literal[True],
) -> tuple[_ParameterTree, A]: ...
@overload
def jacrev[**P](
    f: Callable[P, _ParameterTree],
    argnums: int | tuple[int, ...] = 0,
    *,
    chunk_size: int = 16,
    has_aux: Literal[False] = False,
) -> Callable[P, _ParameterTree]: ...
@overload
def jacrev[A, **P](
    f: Callable[P, tuple[_ParameterTree, A]],
    argnums: int | tuple[int, ...] = 0,
    *,
    chunk_size: int = 16,
    has_aux: Literal[True],
) -> Callable[P, tuple[_ParameterTree, A]]: ...
@overload
def jacfwd[**P](
    f: Callable[P, _ParameterTree],
    argnums: int | tuple[int, ...] = 0,
    *,
    chunk_size: int = 16,
    has_aux: Literal[False] = False,
) -> Callable[P, _ParameterTree]: ...
@overload
def jacfwd[A, **P](
    f: Callable[P, tuple[_ParameterTree, A]],
    argnums: int | tuple[int, ...] = 0,
    *,
    chunk_size: int = 16,
    has_aux: Literal[True],
) -> Callable[P, tuple[_ParameterTree, A]]: ...

jacobian = jacrev

@overload
def hessian[**P](
    f: Callable[P, _ParameterTree],
    argnums: int | tuple[int, ...] = 0,
    *,
    chunk_size: int = 16,
    max_bytes: int = 1073741824,
    has_aux: Literal[False] = False,
) -> Callable[P, _ParameterTree]: ...
@overload
def hessian[A, **P](
    f: Callable[P, tuple[_ParameterTree, A]],
    argnums: int | tuple[int, ...] = 0,
    *,
    chunk_size: int = 16,
    max_bytes: int = 1073741824,
    has_aux: Literal[True],
) -> Callable[P, tuple[_ParameterTree, A]]: ...
def vmap[R, **P](
    f: Callable[P, R],
    in_axes: _BatchAxes = 0,
    out_axes: _BatchAxes = 0,
    *,
    randomness: Literal["error", "same", "different", "split"] = "error",
    strategy: Literal["auto", "program"] = "auto",
) -> Callable[P, R]: ...

class HookHandle:
    def remove(self) -> bool: ...

def detect_anomaly(
    *, check_nan: bool = True, check_inf: bool = True
) -> AbstractContextManager[None]: ...

class GraphNode:
    @property
    def id(self) -> int: ...
    @property
    def op(self) -> str: ...
    @property
    def inputs(self) -> tuple[int | None, ...]: ...
    @property
    def layer(self) -> int: ...
    @property
    def parent_layer(self) -> int: ...
    @property
    def outer(self) -> int | None: ...
    @property
    def snapshot_bytes(self) -> int: ...
    @property
    def shape(self) -> tuple[int, ...] | None: ...
    @property
    def dtype(self) -> str | None: ...

class Graph:
    @property
    def roots(self) -> tuple[int, ...]: ...
    @property
    def nodes(self) -> tuple[GraphNode, ...]: ...
    def to_json(self) -> str: ...
    def to_dot(self) -> str: ...

def graph(outputs: _Tensors) -> Graph: ...
def checkpoint(f: Callable[[Tensor], Tensor], x: Tensor) -> Tensor: ...
def checkpoint_sequential(
    functions: Sequence[Callable[[Tensor], Tensor]],
    x: Tensor,
    *,
    policy: Literal["save", "fixed", "cost"] = "fixed",
    segment_size: int = 1,
    costs: Sequence[int] | None = None,
    budget: int = 1,
) -> Tensor: ...

class custom_vjp[R]:
    def __init__(self, function: Callable[..., R]) -> None: ...
    def __call__(self, *args: Tensor) -> R: ...
    def defvjp[A](
        self,
        forward: Callable[..., tuple[R, A]],
        backward: Callable[[A, R], Sequence[Tensor | None]],
        *,
        supports_higher_order: bool = False,
    ) -> None: ...

type _JvpCallback[R] = Callable[[tuple[Tensor, ...], tuple[Tensor, ...]], tuple[R, R]]

class custom_jvp[R]:
    def __init__(self, function: Callable[..., R]) -> None: ...
    def __call__(self, *args: Tensor) -> R: ...
    def defjvp(self, rule: _JvpCallback[R]) -> _JvpCallback[R]: ...

def gradcheck(
    f: Callable[..., _Tensors],
    inputs: _Tensors,
    *,
    directions: _Tensors | None = None,
    seeds: _Tensors | None = None,
    step: float = 1e-6,
    rtol: float = 1e-5,
    atol: float = 1e-7,
    nonsmooth: Literal["strict", "central", "subgradient"] = "strict",
) -> bool: ...
def gradgradcheck(
    f: Callable[..., _Tensors],
    inputs: _Tensors,
    *,
    directions: _Tensors | None = None,
    seeds: _Tensors | None = None,
    step: float = 1e-6,
    rtol: float = 1e-5,
    atol: float = 1e-7,
    nonsmooth: Literal["strict", "central", "subgradient"] = "strict",
) -> bool: ...

class MixedPrecision:
    def __init__(self, dtype: Literal["float16", "bfloat16"] = "bfloat16") -> None: ...
    @property
    def compute_dtype(self) -> str: ...
    @property
    def output_dtype(self) -> str: ...
    @property
    def reduction_dtype(self) -> str: ...
    @property
    def gradient_dtype(self) -> str: ...
    def master_parameter(self, input: Tensor) -> Tensor: ...
    def compute_copy(self, input: Tensor) -> Tensor: ...

def autocast(
    dtype: Literal["float16", "bfloat16"] = "bfloat16", *, enabled: bool = True
) -> AbstractContextManager[MixedPrecision | None]: ...
def current_autocast() -> MixedPrecision | None: ...

class LossScaler:
    def __init__(
        self,
        initial_scale: float = 65536.0,
        *,
        dynamic: bool = True,
        growth_factor: float = 2.0,
        backoff_factor: float = 0.5,
        growth_interval: int = 2000,
    ) -> None: ...
    @staticmethod
    def fixed(scale: float) -> LossScaler: ...
    @staticmethod
    def dynamic(
        initial_scale: float = 65536.0,
        *,
        growth_factor: float = 2.0,
        backoff_factor: float = 0.5,
        growth_interval: int = 2000,
    ) -> LossScaler: ...
    def scale(self, loss: Tensor) -> Tensor: ...
    def unscale(self, gradient: Tensor) -> Tensor: ...
    def get_scale(self) -> float: ...
    @staticmethod
    def all_finite(gradients: _Tensors) -> bool: ...
    def step(
        self, gradients: _Tensors, update: Callable[[tuple[Tensor, ...]], object]
    ) -> bool: ...
    def state_dict(self) -> dict[str, bool | float | int]: ...
    def load_state_dict(self, state: dict[str, bool | float | int]) -> None: ...
    @staticmethod
    def from_state_dict(state: dict[str, bool | float | int]) -> LossScaler: ...

def parallel_backward(
    workers: int = 4, *, deterministic: bool = True
) -> AbstractContextManager[None]: ...
@overload
def sgd_step(
    params: Tensor,
    gradients: Tensor,
    learning_rate: Tensor,
    *,
    velocity: Tensor | None = None,
    momentum: Tensor | None = None,
    weight_decay: Tensor | None = None,
) -> tuple[Tensor, Tensor]: ...
@overload
def sgd_step(
    params: _ParameterTree,
    gradients: _ParameterTree,
    learning_rate: Tensor,
    *,
    velocity: _ParameterTree = None,
    momentum: Tensor | None = None,
    weight_decay: Tensor | None = None,
) -> tuple[_ParameterTree, _ParameterTree]: ...
def register_pytree_node[T, M](
    cls: type[T],
    flatten: Callable[[T], tuple[Sequence[object], M]],
    unflatten: Callable[[M, tuple[object, ...]], T],
) -> None: ...
def unregister_pytree_node(cls: type[object]) -> None: ...

class _ArrayMetadata:
    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def ndim(self) -> int: ...
    @property
    def size(self) -> int: ...
    @property
    def dtype(self) -> str: ...
    @property
    def device(self) -> str: ...

class TensorSpec(_ArrayMetadata):
    def __init__(
        self, shape: Sequence[int], dtype: str = "float64", device: str = "cpu"
    ) -> None: ...
    @staticmethod
    def of(tensor: Tensor) -> TensorSpec: ...

class Primitive:
    def __init__(
        self,
        name: str,
        *,
        value: Tensor | float | None = None,
        dtype: str | None = None,
        exponent: float | None = None,
        axes: Sequence[int] | None = None,
        keepdim: bool | None = None,
        shape: Sequence[int] | None = None,
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def arity(self) -> int: ...
    def infer(self, *inputs: TensorSpec | Sequence[TensorSpec]) -> TensorSpec: ...
    def execute(self, *inputs: Tensor | Sequence[Tensor]) -> Tensor: ...

type _Operand = Expr | Tensor | float

class Expr(_ArrayMetadata):
    @property
    def id(self) -> int: ...
    @property
    def spec(self) -> TensorSpec: ...
    @property
    def T(self) -> Expr: ...
    def bind(
        self, primitive: Primitive, *args: _Operand | Sequence[_Operand]
    ) -> Expr: ...
    def scalar(self, value: float) -> Expr: ...
    def constant(self, value: Tensor) -> Expr: ...
    def sum(
        self, dim: int | Sequence[int] | None = None, *, keepdim: bool = False
    ) -> Expr: ...
    def mean(
        self, dim: int | Sequence[int] | None = None, *, keepdim: bool = False
    ) -> Expr: ...
    def reshape(self, shape: Sequence[int]) -> Expr: ...
    def reshape_infer(self, shape: Sequence[int]) -> Expr: ...
    def broadcast_as(self, shape: Sequence[int]) -> Expr: ...
    def broadcast_to(self, shape: Sequence[int]) -> Expr: ...
    def permute(self, axes: Sequence[int]) -> Expr: ...
    def transpose(self, dim0: int, dim1: int) -> Expr: ...
    def powf(self, exponent: float) -> Expr: ...
    def weighted_squared_error(self, target: _Operand, weight: _Operand) -> Expr: ...
    def sum_all(self) -> Expr: ...
    def mean_all(self) -> Expr: ...
    def t(self) -> Expr: ...
    def sin(self) -> Expr: ...
    def cos(self) -> Expr: ...
    def neg(self) -> Expr: ...
    def __neg__(self) -> Expr: ...
    def exp(self) -> Expr: ...
    def log(self) -> Expr: ...
    def sqrt(self) -> Expr: ...
    def sigmoid(self) -> Expr: ...
    def tanh(self) -> Expr: ...
    def square(self) -> Expr: ...
    def detach(self) -> Expr: ...
    def stop_gradient(self) -> Expr: ...
    def add(self, rhs: _Operand, /) -> Expr: ...
    def __add__(self, rhs: _Operand, /) -> Expr: ...
    def __radd__(self, rhs: _Operand, /) -> Expr: ...
    def sub(self, rhs: _Operand, /) -> Expr: ...
    def __sub__(self, rhs: _Operand, /) -> Expr: ...
    def __rsub__(self, rhs: _Operand, /) -> Expr: ...
    def mul(self, rhs: _Operand, /) -> Expr: ...
    def __mul__(self, rhs: _Operand, /) -> Expr: ...
    def __rmul__(self, rhs: _Operand, /) -> Expr: ...
    def div(self, rhs: _Operand, /) -> Expr: ...
    def __truediv__(self, rhs: _Operand, /) -> Expr: ...
    def __rtruediv__(self, rhs: _Operand, /) -> Expr: ...
    def pow(self, rhs: _Operand, /) -> Expr: ...
    def __pow__(self, rhs: _Operand, /) -> Expr: ...
    def __rpow__(self, rhs: _Operand, /) -> Expr: ...
    def matmul(self, rhs: _Operand, /) -> Expr: ...
    def __matmul__(self, rhs: _Operand, /) -> Expr: ...
    def __rmatmul__(self, rhs: _Operand, /) -> Expr: ...

class Program:
    def compile(self) -> CompiledProgram: ...
    @property
    def input_specs(self) -> tuple[object, ...]: ...
    @property
    def output_specs(self) -> object: ...
    @property
    def instructions(self) -> list[tuple[Primitive, list[int], TensorSpec]]: ...
    @property
    def outputs(self) -> list[int]: ...
    @property
    def residuals(self) -> list[tuple[int, Tensor]]: ...
    @property
    def instruction_count(self) -> int: ...
    def __call__(self, *args: object) -> object: ...
    def jvp(self) -> Program: ...
    def vjp(self) -> Program: ...
    def grad(self) -> Program: ...
    def vmap(
        self,
        size: int,
        in_axes: int | Sequence[int | None] | None = 0,
        out_axes: int | Sequence[int | None] | None = 0,
    ) -> Program: ...
    def pruned(self) -> Program: ...
    def optimized(self) -> Program: ...
    def specialize(self, *known: object) -> Program: ...

def make_ir(f: Callable[..., object], *inputs: object) -> Program: ...
def eval_shape(f: Callable[..., object], *inputs: object) -> object: ...

class CompiledProgram:
    @property
    def program(self) -> Program: ...
    @property
    def source(self) -> str: ...
    @property
    def loop_count(self) -> int: ...
    @property
    def scratch_bytes(self) -> int: ...
    def export_object(self) -> bytes: ...
    def __call__(self, *args: object) -> object: ...

class Jit:
    def __init__(
        self, f: Callable[..., object], static_argnums: Sequence[int] = ()
    ) -> None: ...
    def __call__(self, *args: object) -> object: ...
    def lower(self, *args: object) -> CompiledProgram: ...
    @property
    def cache_size(self) -> int: ...
    def clear_cache(self) -> None: ...

@overload
def jit(
    f: Callable[..., object], *, static_argnums: int | tuple[int, ...] = ()
) -> Jit: ...
@overload
def jit(
    f: None = None, *, static_argnums: int | tuple[int, ...] = ()
) -> Callable[[Callable[..., object]], Jit]: ...
