"""Separate undefined real derivatives from rounding and empty-domain policies."""

import math

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import autocast, grad, jvp, make_ir, vjp


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_tensor_pow_zero_base_and_undefined_real_partials(dtype):
    x = Tensor([0.0, -0.0, 0.0, 0.0, 2.0, -2.0], dtype=dtype)
    y = Tensor([0.5, 1.0, 2.0, 0.0, 0.0, 2.0], dtype=dtype)

    def loss(a, b):
        return (a**b).sum()

    g = make_ir(loss, x, y).grad()
    for dx, dy in [grad(loss, (0, 1))(x, y), g(x, y), g.compile()(x, y)]:
        np.testing.assert_array_equal(dx.numpy(), [np.inf, 1.0, 0.0, 0.0, 0.0, -4.0])
        np.testing.assert_allclose(
            dy.numpy(), [0.0, 0.0, 0.0, -np.inf, math.log(2), np.nan], rtol=1e-6
        )


def test_noncontiguous_broadcast_power_jvp_and_shared_exponent():
    x = Tensor([[0.0, 2.0], [2.0, 0.0], [0.0, 2.0]]).t()
    y = Tensor([1.0, 2.0, 3.0])
    expected = np.array([2.0, 4.0, 8.0]) * math.log(2)

    def model(base, exponent):
        return base**exponent

    tangents = x.zeros_like(), y.ones_like()
    push = make_ir(model, x, y).jvp()
    for _, dy in [
        jvp(model, (x, y), tangents),
        push(x, y, *tangents),
        push.compile()(x, y, *tangents),
    ]:
        np.testing.assert_allclose(dy.numpy().sum(axis=0), expected)
    pull = make_ir(lambda a, b: model(a, b).sum(), x, y).grad()
    np.testing.assert_allclose(pull(x, y)[1].numpy(), expected)


@pytest.mark.parametrize(("name", "scale"), [("sigmoid", 1), ("tanh", 2)])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_saturated_first_through_third_derivatives(name, scale, sign):
    x = Tensor(sign * 40.0 / scale)
    first = scale**2 * math.exp(-40.0)
    op = getattr(Tensor, name)
    staged = make_ir(lambda a: getattr(a, name)(), x)
    for exact in [first, -sign * scale * first, scale**2 * first]:
        op = grad(op)
        staged = staged.grad()
        for value in [op(x), staged(x)[0]]:
            assert value.item() == pytest.approx(exact, abs=0.0, rel=1e-13)


@pytest.mark.parametrize(
    ("dtype", "subnormal"), [("float32", 95.0), ("float64", 720.0)]
)
def test_exp_and_sigmoid_finite_extremes_nan_inf_and_underflow(dtype, subnormal):
    values = np.array(
        [
            -np.inf,
            -np.finfo(dtype).max,
            -subnormal,
            0.0,
            subnormal,
            np.finfo(dtype).max,
            np.inf,
            np.nan,
        ],
        dtype=dtype,
    )
    x = Tensor.from_numpy(values)
    tail = math.exp(-subnormal)
    assert 0 < tail < np.finfo(dtype).tiny
    for name, expected in [
        ("exp", [0.0, 0.0, tail, 1.0, np.inf, np.inf, np.inf, np.nan]),
        ("sigmoid", [0.0, 0.0, tail, 0.25, tail, 0.0, 0.0, np.nan]),
    ]:

        def loss(t, op=name):
            return getattr(t, op)().sum()

        program = make_ir(loss, x).grad()
        for dx in [grad(loss)(x), program(x)[0], program.compile()(x)[0]]:
            np.testing.assert_allclose(
                dx.numpy(), np.array(expected, dtype=dtype), rtol=1e-6, atol=0.0
            )


def test_empty_sum_and_undefined_mean():
    x = Tensor.from_numpy(np.empty((2, 0, 3)))

    def loss(t):
        return t.sum(1).sum()

    p = make_ir(loss, x)
    assert loss(x).item() == p(x).item() == 0.0
    for dx in [grad(loss)(x), p.grad()(x)[0], p.grad().compile()(x)[0]]:
        assert dx.shape == (2, 0, 3)
    with pytest.raises(RuntimeError, match="empty reduction"):
        x.mean(1)
    with pytest.raises(ValueError, match="empty reduction"):
        make_ir(lambda t: t.mean(1), x)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_mixed_precision_product_overflow_preserves_f32_gradients(dtype):
    x = Tensor([[0.0, -0.0], [65504.0, 65504.0]], dtype="float32").t()
    y = Tensor([[1.0], [2.0]], dtype="float32")
    with autocast(dtype):
        value, pull = vjp(Tensor.__matmul__, x, y)
    dx, dy = pull(value.ones_like())
    rounded = x.astype(dtype).astype("float32").numpy()
    assert value.dtype == dx.dtype == dy.dtype == "float32"
    # The product rounds in compute precision before widening to F32.
    ref = np.full((2, 1), np.inf) if dtype == "float16" else rounded @ y.numpy()
    np.testing.assert_array_equal(value.numpy(), ref)
    np.testing.assert_array_equal(dx.numpy(), [[1.0, 2.0], [1.0, 2.0]])
    np.testing.assert_array_equal(dy.numpy(), rounded.sum(axis=0)[:, None])


@pytest.mark.parametrize("base", [0.0, 2.0])
def test_fixed_base_exponent_derivatives(base):
    x, y = Tensor(base), Tensor(2.0)

    def power(exponent):
        return x**exponent

    eager = power
    staged = make_ir(power, y)
    for order in range(1, 4):
        eager = grad(eager)
        staged = staged.grad()
        exact = 0.0 if base == 0.0 else base**2 * math.log(base) ** order
        for dx in (eager(y), staged(y)[0]):
            assert dx.item() == pytest.approx(exact, rel=1e-13, abs=0.0)


def test_pow_subnormal_base_zero_exponent():
    x = Tensor(1e-310, dtype="float64")
    y = Tensor(0.0, dtype="float64")

    def loss(a, b):
        return a.pow(b)

    p = make_ir(loss, x, y)
    for dx, dy in (grad(loss, (0, 1))(x, y), p.grad()(x, y), p.grad().compile()(x, y)):
        assert dx.numpy().item() == 0.0
        assert dy.numpy().item() == pytest.approx(math.log(1e-310))
