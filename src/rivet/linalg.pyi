from typing import Literal

import numpy as np

from ._tensor import Tensor

type _Input = Tensor | np.ndarray
type _Side = Literal["left", "right"]

def matrix_exp(matrix: _Input) -> _Input: ...
def matrix_power(matrix: _Input, exponent: int) -> _Input: ...
def qr(matrix: _Input) -> tuple[_Input, _Input]: ...
def lu(matrix: _Input) -> tuple[_Input, _Input, _Input]: ...
def lstsq(matrix: _Input, rhs: _Input) -> _Input: ...
def pinv(matrix: _Input) -> _Input: ...
def eig(matrix: _Input) -> tuple[_Input, _Input]: ...
def eigh(matrix: _Input, *, upper: bool = False) -> tuple[_Input, _Input]: ...
def eigvalsh(matrix: _Input, *, upper: bool = False) -> _Input: ...
def svd(matrix: _Input) -> tuple[_Input, _Input, _Input]: ...
def svdvals(matrix: _Input) -> _Input: ...
def matmul(lhs: _Input, rhs: _Input, *, broadcast: bool = True) -> _Input: ...
def addmm(
    add: _Input, lhs: _Input, rhs: _Input, *, alpha: float = 1.0, beta: float = 1.0
) -> _Input: ...
def addbmm(
    add: _Input, lhs: _Input, rhs: _Input, *, alpha: float = 1.0, beta: float = 1.0
) -> _Input: ...
def baddbmm(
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
def cholesky(matrix: _Input, *, upper: bool = False) -> _Input: ...
def cholesky_solve(
    factor: _Input, rhs: _Input, *, upper: bool = False, vector: bool | None = None
) -> _Input: ...
def solve(
    matrix: _Input, rhs: _Input, *, transpose: bool = False, vector: bool | None = None
) -> _Input: ...
def inverse(matrix: _Input) -> _Input: ...
def det(matrix: _Input) -> _Input: ...
def slogdet(matrix: _Input) -> tuple[_Input, _Input]: ...
def sparse_solve(
    values: _Input,
    columns: _Input,
    row_ptr: _Input,
    rhs: _Input,
    *,
    transpose: bool = False,
) -> _Input: ...
