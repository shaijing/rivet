from typing import Literal

import numpy as np

from ._tensor import Tensor

type _Input = Tensor | np.ndarray
type _Side = Literal["left", "right"]

def openblas_info() -> tuple[
    Literal["serial", "pthread", "openmp", "unknown"], int
]: ...
def solve(a: _Input, b: _Input) -> _Input: ...
def inv(a: _Input) -> _Input: ...
def det(a: _Input) -> _Input: ...
def cholesky(a: _Input) -> _Input: ...
def qr(a: _Input) -> tuple[_Input, _Input]: ...
def lu(a: _Input) -> tuple[_Input, _Input, _Input]: ...
def svd(a: _Input) -> tuple[_Input, _Input, _Input]: ...
def eigh(a: _Input) -> tuple[_Input, _Input]: ...
def matmul(lhs: _Input, rhs: _Input, *, broadcast: bool = True) -> _Input: ...
def addmm(
    add: _Input, lhs: _Input, rhs: _Input, *, alpha: float = 1.0, beta: float = 1.0
) -> _Input: ...
def batched_addmm(
    add: _Input,
    lhs: _Input,
    rhs: _Input,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
    reduce: bool = False,
) -> _Input: ...
def addmv(
    add: _Input,
    matrix: _Input,
    vector: _Input,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> _Input: ...
def addr(
    add: _Input, x: _Input, y: _Input, *, alpha: float = 1.0, beta: float = 1.0
) -> _Input: ...
def batch_mv(matrix: _Input, vector: _Input, *, transpose: bool = False) -> _Input: ...
def batch_addmv(
    add: _Input,
    matrix: _Input,
    vector: _Input,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
    transpose: bool = False,
) -> _Input: ...
def gram(matrix: _Input, *, transpose: bool = False) -> _Input: ...
def gram_update(
    add: _Input,
    matrix: _Input,
    *,
    transpose: bool = False,
    alpha: float = 1.0,
    beta: float = 1.0,
    upper: bool = False,
) -> _Input: ...
def symmetric_rank1_update(
    add: _Input,
    x: _Input,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
    upper: bool = False,
) -> _Input: ...
def symmetric_rank2_update(
    add: _Input,
    x: _Input,
    y: _Input,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
    upper: bool = False,
) -> _Input: ...
def symmetric_rank2k_update(
    add: _Input,
    a: _Input,
    b: _Input,
    *,
    transpose: bool = False,
    alpha: float = 1.0,
    beta: float = 1.0,
    upper: bool = False,
) -> _Input: ...
def symmetric_mv(matrix: _Input, rhs: _Input, *, upper: bool = False) -> _Input: ...
def triangular_mv(
    matrix: _Input, rhs: _Input, *, upper: bool = False, unit_diagonal: bool = False
) -> _Input: ...
def matrix_copy(
    matrix: _Input, *, transpose: bool = False, alpha: float = 1.0
) -> _Input: ...
def symmetric_matmul(
    matrix: _Input, rhs: _Input, *, upper: bool = False, side: _Side = "left"
) -> _Input: ...
def triangular_matmul(
    matrix: _Input,
    rhs: _Input,
    *,
    upper: bool = False,
    unit_diagonal: bool = False,
    transpose: bool = False,
    side: _Side = "left",
) -> _Input: ...
def triangular_solve(
    matrix: _Input,
    rhs: _Input,
    *,
    upper: bool = False,
    unit_diagonal: bool = False,
    transpose: bool = False,
    side: _Side = "left",
    vector: bool = False,
) -> _Input: ...
def batch_triangular_solve(
    matrix: _Input,
    rhs: _Input,
    *,
    upper: bool = False,
    unit_diagonal: bool = False,
    transpose: bool = False,
    side: _Side = "left",
) -> _Input: ...
def batch_triangular_solve_vector(
    matrix: _Input,
    rhs: _Input,
    *,
    upper: bool = False,
    unit_diagonal: bool = False,
    transpose: bool = False,
    side: _Side = "left",
) -> _Input: ...
def argmax_abs(x: _Input) -> int: ...
def givens_rotation(a: float, b: float) -> tuple[float, float, float] | None: ...
def dot(lhs: _Input, rhs: _Input) -> _Input: ...
def mv(matrix: _Input, vector: _Input) -> _Input: ...
def norm(x: _Input) -> _Input: ...
def norm_l1(x: _Input) -> _Input: ...
def outer(x: _Input, y: _Input) -> _Input: ...
