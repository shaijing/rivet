"""Analytic oracles for the adaptive mesh and implicit optimization layer."""

import math

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import (
    AutogradError,
    OdeSolution,
    grad,
    implicit_ridge,
    jvp,
    ode_solve,
    vjp,
)


@pytest.mark.parametrize("strategy", ["unroll", "adjoint"])
def test_ode_tolerance_and_replay(strategy):
    y0, k = Tensor(1.5), Tensor(2.0)

    def measure(tol):
        calls = []
        solutions = []

        def rhs(time, y, rate):
            calls.append(time)
            return y * rate

        def terminal(y, rate):
            result = ode_solve(
                rhs,
                y,
                0.0,
                1.0,
                params=[rate],
                strategy=strategy,
                initial_steps=1,
                checkpoint_interval=3,
                rtol=tol,
                atol=tol * 0.01,
            )
            solutions.append(result)
            return result.value

        value, pull = vjp(terminal, y0, k)
        sol = solutions[0]
        assert isinstance(sol, OdeSolution)
        assert sol.rejected_steps > 0
        assert (
            len(calls)
            == sol.evaluations
            == 12 * (sol.accepted_steps + sol.rejected_steps)
        )
        assert sol.checkpoints == (
            math.ceil(sol.accepted_steps / 3) if strategy == "adjoint" else 0
        )
        dy, dk = pull(Tensor(1.0))
        assert len(calls) - sol.evaluations == (
            8 * sol.accepted_steps if strategy == "adjoint" else 0
        )
        return np.abs(
            np.array([value.item(), dy.item(), dk.item()])
            - math.exp(2) * np.array([1.5, 1.0, 1.5])
        )

    errors = [measure(tol) for tol in (1e-3, 1e-6, 1e-9)]
    assert np.all(np.diff(errors, axis=0) < 0)
    assert np.max(errors[-1]) < 1e-6


@pytest.mark.parametrize("strategy", ["unroll", "adjoint"])
def test_backward_time_with_multiple_parameters_and_higher_derivatives(strategy):
    # y'=k*y+c integrated from t=1 to t=0 at c=0.
    def terminal(k, c):
        return ode_solve(
            lambda t, y, a, b: y * a + b,
            Tensor([1.0, 2.0]),
            1.0,
            0.0,
            params=(k, c),
            strategy=strategy,
            checkpoint_interval=2,
            rtol=1e-8,
            atol=1e-10,
        ).value.sum()

    k, c = Tensor(1.0), Tensor([0.0, 0.0])
    _, tangent = jvp(terminal, (k, c), (Tensor(2.0), Tensor([3.0, 4.0])))
    assert tangent.item() == pytest.approx(-6 / math.e + 7 * (1 / math.e - 1), abs=2e-6)
    assert grad(grad(terminal))(k, c).item() == pytest.approx(3 / math.e, abs=2e-6)


def test_invalid_ode_and_zero_duration():
    y = Tensor(1.0)
    result = ode_solve(lambda t, v: v, y, 2.0, 2.0)
    assert result.value.item() == 1 and result.evaluations == 0
    for kwargs in [
        {"strategy": "bad"},
        {"max_steps": 1},
        {"checkpoint_interval": 0},
        {"atol": 0.0},
        {"rtol": math.nan},
    ]:
        with pytest.raises(ValueError):
            ode_solve(lambda t, v: v, y, 0.0, 1.0, **kwargs)
    with pytest.raises(ValueError, match="shape"):
        ode_solve(lambda t, v: Tensor([1.0]), y, 0.0, 1.0)
    with pytest.raises(ValueError, match="nonfinite"):
        ode_solve(lambda t, v: Tensor(math.inf), y, 0.0, 1.0)


def test_ridge_stationarity_jvp_and_vjp():
    a = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    b = np.array([1.0, 4.0, 1.0])
    penalty = 0.5
    h = a.T @ a + penalty * np.eye(2)
    x = np.linalg.solve(h, a.T @ b)
    residual = b - a @ x
    seed = np.array([0.75, -0.125])
    q = np.linalg.solve(h, seed)
    da, db, dp = 0.3 * a - 0.2, b + 1.0, 0.75
    dx = np.linalg.solve(h, da.T @ residual + a.T @ (db - da @ x) - dp * x)
    args = Tensor.from_numpy(a), Tensor.from_numpy(b), Tensor(penalty)
    directions = Tensor.from_numpy(da), Tensor.from_numpy(db), Tensor(dp)
    value, pull = vjp(implicit_ridge, *args)
    np.testing.assert_allclose(value.numpy(), x, atol=1e-12)
    gradients = pull(Tensor.from_numpy(seed))
    expected = (np.outer(residual, q) - np.outer(a @ q, x), a @ q, -q @ x)
    for g, e in zip(gradients, expected, strict=True):
        np.testing.assert_allclose(g.numpy(), e, atol=1e-12)
    np.testing.assert_allclose(
        jvp(implicit_ridge, args, directions)[1].numpy(), dx, atol=1e-12
    )

    # Directional finite differences use fresh stationary points.
    for hstep in (1e-4, 5e-5):

        def solve_at(step):
            return implicit_ridge(
                *(u + step * v for u, v in zip(args, directions, strict=True))
            ).numpy()

        fd = (solve_at(hstep) - solve_at(-hstep)) / (2 * hstep)
        np.testing.assert_allclose(fd, dx, rtol=1e-7, atol=1e-9)
    with pytest.raises(AutogradError, match="HigherOrderUnsupported"):
        grad(grad(lambda p: implicit_ridge(args[0], args[1], p).sum()))(args[2])


def test_ridge_invalid_inputs_and_iteration_budget():
    a, b = Tensor([[1.0, 0.0], [0.0, 2.0]]), Tensor([2.0, 5.0])
    for penalty in (0.0, -1.0, math.nan, [1.0]):
        with pytest.raises(ValueError):
            implicit_ridge(a, b, Tensor(penalty))
    with pytest.raises(ValueError, match="converge"):
        implicit_ridge(a, b, Tensor(1.0), max_steps=1)


def test_single_precision_shared_ridge_fixture_and_ode_agreement():
    def f32(value):
        return Tensor.from_numpy(np.array(value, dtype=np.float32))

    a, b, penalty = f32([[1, 0], [0, 2]]), f32([2, 5]), f32(1)
    value, pull = vjp(implicit_ridge, a, b, penalty)
    np.testing.assert_allclose(value.numpy(), [1, 2], atol=1e-6)
    for g, ref in zip(pull(b), ([[0, -1], [-1, -3]], [1, 2], -3), strict=True):
        np.testing.assert_allclose(g.numpy(), ref, atol=1e-6)

    def solve(strategy):
        def model(y, k):
            return ode_solve(
                lambda t, state, rate: state * rate,
                y,
                0.0,
                1.0,
                params=[k],
                strategy=strategy,
                checkpoint_interval=2,
                rtol=1e-5,
            ).value

        state, pull = vjp(model, b, penalty)
        return state, *pull(b)

    for x, y, ref in zip(
        solve("unroll"),
        solve("adjoint"),
        (b.numpy() * math.e, b.numpy() * math.e, 29 * math.e),
        strict=True,
    ):
        np.testing.assert_allclose(x.numpy(), y.numpy(), rtol=1e-6)
        np.testing.assert_allclose(x.numpy(), ref, rtol=1e-4)
