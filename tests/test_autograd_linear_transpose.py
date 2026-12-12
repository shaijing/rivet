"""One primal trace supports both tangent and cotangent sweeps."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import AutogradError, grad, linear_transpose, linearize, vjp


def scalar(x):
    return Tensor(x, dtype="float64")


def test_bidirectional_linearization_shares_residuals():
    calls = []

    def f(p, b):
        calls.append(1)
        z = p["x"] * b
        return {"pair": (z, z), "constant": scalar(1)}

    p = {"x": scalar(2), "unused": scalar(7), "meta": None}
    b = scalar(3)
    _, lin = linearize(f, p, b)
    with pytest.raises((TypeError, ValueError)):
        lin.transpose({})

    def evaluate(i):
        z = lin({"x": scalar(i), "unused": scalar(0), "meta": None}, scalar(1))
        g, db = lin.transpose({"pair": (scalar(1), scalar(i)), "constant": scalar(1)})
        assert g["unused"].item() == 0 and g["meta"] is None
        assert z["constant"].item() == 0
        assert (
            z["pair"][0].item() + i * z["pair"][1].item()
            == i * g["x"].item() + db.item()
        )
        return db.item()

    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(evaluate, range(8))) == [2 * (i + 1) for i in range(8)]
    assert calls == [1]


def test_cotangent_and_outer_parameters():
    x = scalar(2)
    _, lin = linearize(Tensor.sin, x)
    assert grad(lambda g: lin.transpose(g)[0])(x).item() == pytest.approx(np.cos(2))
    assert grad(lin)(x).item() == pytest.approx(np.cos(2))

    def f(a):
        adjoint = linear_transpose(lambda v: a * v, scalar(0))
        return adjoint(a)[0]

    assert grad(f)(x).item() == 4
    saved = []

    def mixed(a):
        _, local = linearize(lambda t: t**3, a)
        saved.append(local)
        return grad(lambda g: local.transpose(g)[0])(a)

    assert grad(mixed)(x).item() == 12
    with pytest.raises(AutogradError):
        saved[0].transpose(x)
    with pytest.raises(AutogradError):
        lin.transpose(Tensor.ones((1,), dtype="float64"))
    assert lin.transpose(x)[0].item() == pytest.approx(2 * np.cos(2))


def test_rectangular_transpose_matches_vjp():
    a = np.arange(6, dtype="float64").reshape(2, 3)
    x = np.arange(3, dtype="float64")
    y = np.array([1.0, -2.0])
    ref = a.T @ y
    mat, primal, seed = map(Tensor.from_numpy, (a, x, y))
    transpose = linear_transpose(mat.matmul, primal)
    (actual,) = transpose(seed)
    np.testing.assert_array_equal(actual.numpy(), ref)
    np.testing.assert_array_equal(
        actual.numpy(), vjp(mat.matmul, primal)[1](seed).numpy()
    )
