"""Implicit equations differentiate the residual and solve its transpose."""

import math

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import (
    AutogradError,
    ImplicitOperator,
    custom_linear_solve,
    custom_root,
    grad,
    is_grad_enabled,
    jvp,
    vjp,
)

TOL = {"rtol": 1e-11, "atol": 1e-12}


def richardson(operator, rhs):
    assert isinstance(operator, ImplicitOperator)
    assert not is_grad_enabled() and not rhs.requires_grad
    x = rhs.zeros_like()
    for _ in range(60):
        x = x + 0.25 * (rhs - operator(x))
    # An opaque numerical return must still have the implicit derivative.
    return Tensor.from_numpy(x.numpy().copy())


def test_nonsymmetric_system_uses_transpose_and_differentiates_matrix_and_rhs():
    a = Tensor([[2.0, 1.0], [0.0, 3.0]])
    b = Tensor([4.0, 6.0])
    calls = []

    def transpose_solve(at, g):
        calls.append(1)
        np.testing.assert_array_equal(at(g.ones_like()).numpy(), [2, 4])
        return richardson(at, g)

    def solve(matrix, rhs):
        return custom_linear_solve(
            lambda v, m: m @ v,
            rhs,
            richardson,
            transpose_solve,
            params=(matrix,),
            **TOL,
        )

    da = Tensor([[1.0, 0.0], [0.0, 0.0]])
    db = Tensor([3.0, 3.0])
    x, dx = jvp(solve, (a, b), (da, db))
    np.testing.assert_allclose(x.numpy(), [1, 2])
    np.testing.assert_allclose(dx.numpy(), [0.5, 1])
    assert calls == []
    _, pull = vjp(solve, a, b)
    seed = Tensor([2.0, 3.0])
    ga, gb = pull(seed)
    np.testing.assert_allclose(ga.numpy(), [[-1, -2], [-2 / 3, -4 / 3]])
    np.testing.assert_allclose(gb.numpy(), [1, 2 / 3])
    np.testing.assert_allclose(pull(-seed)[1].numpy(), [-1, -2 / 3])
    assert calls == [1, 1]
    lhs = (dx * seed).sum()
    rhs = (da * ga).sum() + (db * gb).sum()
    assert lhs.item() == pytest.approx(rhs.item())


def fixed_point(operator, x):
    assert not is_grad_enabled() and not x.requires_grad
    for _ in range(30):
        x = x - operator(x)
    return Tensor(x.item())


def scalar_solve(operator, rhs):
    return rhs / operator(rhs.ones_like())


def test_nonlinear_fixed_point_differentiates_equation_and_ignores_guess():
    def root(p, initial):
        return custom_root(
            lambda x, p: x - (0.25 * x + p).tanh(),
            initial,
            fixed_point,
            scalar_solve,
            scalar_solve,
            params=(p,),
            **TOL,
        )

    p, guess = Tensor(math.atanh(0.5) - 0.125), Tensor(0.0)
    x, dx = jvp(root, (p, guess), (Tensor(2.0), Tensor(7.0)))
    assert x.item() == pytest.approx(0.5)
    assert dx.item() == pytest.approx(24 / 13)
    dp, dguess = grad(root, (0, 1))(p, guess)
    assert dp.item() == pytest.approx(12 / 13)
    assert dguess.item() == 0
    with pytest.raises(AutogradError) as error:
        grad(grad(root))(p, guess)
    assert error.value.kind == "HigherOrderUnsupported"


def test_bad_residuals_and_nonfinite_solutions_fail_before_commit():
    x = Tensor(2.0).require_grad()

    def twice(v):
        return 2 * v

    def zero(op, b):
        return b.zeros_like()

    with pytest.raises(RuntimeError, match="converge"):
        custom_linear_solve(twice, x, zero, scalar_solve)
    with pytest.raises(RuntimeError, match="nonfinite"):
        custom_linear_solve(twice, x, lambda op, b: Tensor(math.nan), scalar_solve)
    with pytest.raises(RuntimeError, match="shape"):
        custom_linear_solve(twice, x, lambda op, b: b.reshape((1,)), scalar_solve)
    with pytest.raises(RuntimeError, match="tolerances"):
        custom_linear_solve(twice, x, scalar_solve, scalar_solve, atol=-1)
    with pytest.raises(AutogradError, match="homogeneous"):
        custom_linear_solve(Tensor.square, x, scalar_solve, scalar_solve)
    with pytest.raises(RuntimeError, match="converge"):
        custom_root(
            lambda t, p: t - p,
            Tensor(0.0),
            zero,
            scalar_solve,
            scalar_solve,
            params=(x,),
        )
    y = custom_linear_solve(twice, x, scalar_solve, zero)
    with pytest.raises(RuntimeError, match="transpose_solve"):
        y.backward()
    assert x.grad is None and is_grad_enabled()
    custom_linear_solve(twice, x, scalar_solve, scalar_solve).backward()
    assert x.grad.item() == 0.5


def test_solver_callback_exceptions_keep_type_and_leave_the_pullback_reusable():
    def fail_once(operator, rhs):
        if pending:
            pending.pop()
            raise LookupError("interrupted solve")
        return scalar_solve(operator, rhs)

    pending = [True]
    x = Tensor(2.0)
    _, pull = vjp(
        lambda b: custom_linear_solve(lambda y: y * 2, b, scalar_solve, fail_once), x
    )
    with pytest.raises(LookupError, match="interrupted solve"):
        pull(x)
    assert pull(x).item() == 1


def test_large_diagonal_operator_needs_only_vector_storage():
    x = Tensor.ones((65_536,), dtype="float32")

    def loss(b):
        return custom_linear_solve(lambda t: t * 2, b, scalar_solve, scalar_solve).sum()

    # A dense Jacobian would occupy 16 GiB.
    dx = grad(loss)(x)
    assert dx.shape == x.shape and dx.dtype == x.dtype
    assert dx.sum().item() == 32_768
