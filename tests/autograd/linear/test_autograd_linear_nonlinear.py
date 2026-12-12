"""Analytic checks for coefficients shared by eager and staged linearization."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import linear_transpose, linearize, make_ir


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    ("function", "slope"),
    [
        (lambda x: x.sin(), np.cos),
        (lambda x: x.cos(), lambda x: -np.sin(x)),
        (lambda x: x.exp(), np.exp),
        (lambda x: x.log(), np.reciprocal),
        (lambda x: x.sqrt(), lambda x: 0.5 / np.sqrt(x)),
        (lambda x: x.tanh(), lambda x: np.cosh(x) ** -2),
        (lambda x: x.sigmoid(), lambda x: 0.25 / np.cosh(x / 2) ** 2),
        (lambda x: x**2.5, lambda x: 2.5 * x**1.5),
    ],
)
def test_diagonal_maps(dtype, function, slope):
    # Both tanh(40) and sigmoid(40) round to one, even in float64.
    data = np.array([0.5, 1.25, 40.0])
    x = Tensor(data.tolist(), dtype=dtype)
    v = Tensor([1.0, -2.0, 3.0], dtype=dtype)
    w = Tensor([-0.5, 1.0, 2.0], dtype=dtype)
    p = make_ir(function, x)
    _, staged = p.linearize()(x)
    _, push = linearize(function, x)
    rtol = 2e-6 if dtype == "float32" else 2e-14

    def check(actual, direction):
        assert actual.dtype == dtype
        np.testing.assert_allclose(
            actual.numpy(), slope(data) * direction.numpy(), rtol=rtol, atol=0.0
        )

    check(p.jvp()(x, v)[1], v)
    check(p.vjp()(x, w)[0], w)
    for handle in (staged, push.verified()):
        check(handle(v), v)
        reverse = linear_transpose(handle)
        check(reverse(w)[0], w)
        check(linear_transpose(reverse)(v), v)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_shared_power_and_division(dtype):
    def loss(x, b):
        z = x**b
        return (z / b + z).mean(1, keepdim=True)

    def tensor(data):
        return Tensor(data, dtype=dtype)

    x = tensor([[1.0, 2.0], [0.5, 1.5]])
    b = tensor([2.0, 3.0])
    dx = tensor([[1.0, 2.0], [3.0, 4.0]])
    db = tensor([-1.0, 2.0])
    seed = tensor([[2.0], [-3.0]])
    a, e = x.numpy().astype(float), b.numpy().astype(float)
    da = (1 + 1 / e) * e * a ** (e - 1)
    de = a**e * ((1 + 1 / e) * np.log(a) - 1 / e**2)
    expected = (da * dx.numpy() + de * db.numpy()).mean(1, keepdims=True)
    pair = make_ir(loss, x, b).linearize()
    _, staged = pair(x, b)
    _, push = linearize(loss, x, b)
    rtol = 2e-6 if dtype == "float32" else 2e-14
    for handle in (staged, push.verified()):
        np.testing.assert_allclose(handle(dx, db).numpy(), expected, rtol=rtol)
        gx, gb = linear_transpose(handle)(seed)
        np.testing.assert_allclose(gx.numpy(), da * seed.numpy() / 2, rtol=rtol)
        np.testing.assert_allclose(
            gb.numpy(), (de * seed.numpy()).sum(0) / 2, rtol=rtol
        )
