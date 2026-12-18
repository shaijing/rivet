import math

import numpy as np
import pytest

import rivet as rv
from rivet import Tensor


def scalar(x):
    return Tensor(float(x), dtype="float64")


def derivative(f):
    return lambda x: rv.grad(f, x)


@pytest.mark.parametrize(
    "name",
    [
        "exp",
        "expm1",
        "log",
        "log1p",
        "sqrt",
        "rsqrt",
        "recip",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "sinh",
        "cosh",
        "tanh",
        "asinh",
        "acosh",
        "atanh",
        "sigmoid",
        "erf",
        "softplus",
        "silu",
        "gelu",
        "gelu_erf",
        "deg2rad",
        "rad2deg",
        "abs",
        "relu",
        "leaky_relu",
        "square",
        "floor",
        "ceil",
        "round",
        "sign",
        "trunc",
    ],
)
def test_grad_and_jet_against_four_numerical_derivatives(name):
    # Fit a local polynomial using only primal samples. Stay within a smooth
    # branch for piecewise functions and inside the domain of inverse functions.
    x0 = 1.7 if name == "acosh" else 0.61
    x = scalar(x0)

    def f(a):
        return getattr(a, name)()

    nodes = np.arange(-5, 6) * 0.009
    values = np.array([f(scalar(x0 + t)).numpy().item() for t in nodes])
    coeff = np.polynomial.polynomial.polyfit(nodes, values - values[5], 10)
    _, series = rv.jet(f, x, [scalar(1), scalar(0), scalar(0), scalar(0)])
    for order, term in enumerate(series, 1):
        f = derivative(f)
        expected = math.factorial(order) * coeff[order]
        actual = f(x).numpy()
        np.testing.assert_allclose(
            actual, expected, atol=[1e-9, 1e-8, 1e-7, 2e-5][order - 1], rtol=1e-6
        )
        np.testing.assert_allclose(term.numpy(), actual, atol=1e-10, rtol=1e-10)


def test_mixed_power_at_zero_exponent():
    h = rv.hessian(lambda x, y: x.pow(y), (scalar(2), scalar(0)))
    np.testing.assert_allclose(
        [[v.numpy().item() for v in row] for row in h],
        [[0.0, 0.5], [0.5, math.log(2) ** 2]],
    )


def test_product_zero_polynomial_and_mixed_axes():
    x = scalar(0)

    def f(t):
        return Tensor.stack([t, t, t, t, scalar(3)]).prod()

    _, terms = rv.jet(f, x, [scalar(1), x, x, x])
    for term, expected in zip(terms, [0.0, 0.0, 0.0, 72.0], strict=True):
        f = derivative(f)
        assert term.numpy() == f(x).numpy() == expected
    a = Tensor.from_numpy(
        np.array([[[0.0, 1.0], [0.0, 2.0]], [[3.0, 4.0], [5.0, 6.0]]])
    )

    def f(t):
        return t.prod((0, 2), keepdim=True)

    np.testing.assert_allclose(rv.jacrev(f, a).numpy(), rv.jacfwd(f, a).numpy())


@pytest.mark.parametrize("shape", [(), (3,), (2, 3), (0,), (2, 0, 3)])
def test_dense_jacobian_layout_and_empty_axes(shape):
    x = Tensor.from_numpy(np.full(shape, 2.0, dtype=np.float64))
    identity = np.eye(math.prod(shape)).reshape(shape + shape)
    for jac in [rv.jacfwd, rv.jacrev]:
        j = jac(lambda a: a.square(), x)
        assert j.shape == shape + shape
        np.testing.assert_array_equal(j.numpy(), 4 * identity)
    h = rv.hessian(lambda a: a.square().sum(), x)
    np.testing.assert_array_equal(h.numpy(), 2 * identity)


def test_multi_input_and_output_blocks():
    calls = 0

    def f(x, y):
        nonlocal calls
        calls += 1
        return [x * y, x.dot(x)]

    x = Tensor.from_numpy(np.array([1.0, 2.0]))
    xs = (x, scalar(3))
    for jac in [rv.jacfwd, rv.jacrev]:
        j = jac(f, xs)
        assert isinstance(j, list) and isinstance(j[0], tuple)
        np.testing.assert_allclose(j[0][0].numpy(), 3 * np.eye(2))
        np.testing.assert_allclose(j[0][1].numpy(), [1, 2])
        np.testing.assert_allclose(j[1][0].numpy(), [2, 4])
        assert j[1][1].numpy() == 0.0
    h = rv.hessian(f, xs)
    assert calls == 3
    np.testing.assert_allclose(h[0][1][0].numpy(), np.eye(2))
    np.testing.assert_allclose(h[0][0][1].numpy(), np.eye(2))
    np.testing.assert_allclose(h[1][0][0].numpy(), 2 * np.eye(2))


def test_jet_options_tree_composition_and_callback_count():
    calls = 0

    def f(x, y):
        nonlocal calls
        calls += 1
        return (x * y, x + y, scalar(7))

    x, y = scalar(1), scalar(2)
    terms = ([scalar(2), scalar(3), scalar(0)], [scalar(3), scalar(4), scalar(0)])
    _, (product, total, constant) = rv.jet(f, (x, y), terms, factorial_scaled=False)
    assert calls == 1
    np.testing.assert_allclose([t.numpy().item() for t in product], [7, 16, 17])
    np.testing.assert_allclose([t.numpy().item() for t in total], [5, 7, 0])
    np.testing.assert_allclose([t.numpy().item() for t in constant], 0)
    _, empty = rv.jet(lambda t: t, x, [])
    assert empty == []
    seeds = [x] + [scalar(0)] * 9
    _, s = rv.jet(lambda t: t.exp().sin(), x, seeds)
    assert len(s) == 10
    _, s = rv.jet(lambda t: t.exp(), x, seeds)
    np.testing.assert_allclose([d.numpy().item() for d in s], math.e)
    _, s = rv.jet(lambda t: rv.grad(lambda u: u.powf(4), t), x, seeds[:3])
    np.testing.assert_allclose([d.numpy().item() for d in s], [12, 24, 24])
    d = rv.grad(lambda t: rv.jet(lambda u: u.powf(4), t, seeds[:3])[1][-1], x)
    assert d.numpy() == 24.0


def test_errors_restore_outer_scope():
    x = scalar(1)
    with pytest.raises(ValueError, match="equal order"):
        rv.jet(lambda a, b: a + b, (x, x), ([x], [x, x]))
    with pytest.raises(ValueError, match="shape"):
        rv.jet(lambda t: t, x, [Tensor([1.0])])
    with pytest.raises(ValueError, match="floating"):
        rv.jacfwd(lambda t: t.gt(0.0), x)

    def fail(t):
        raise KeyError("sentinel")

    for func in (rv.jacfwd, rv.jacrev, rv.hessian, lambda f, t: rv.jet(f, t, [x, x])):
        with pytest.raises(KeyError, match="sentinel"):
            func(fail, x)
        assert rv.TransformContext.current() is None


def test_aliased_inputs_have_independent_derivative_slots():
    x = scalar(2)
    da, db = rv.grad(lambda a, b: a * b, (x, x))
    assert da.numpy() == db.numpy() == 2
    _, dy = rv.jvp(lambda a, b: a * b, (x, x), (scalar(1), scalar(-2)))
    assert dy.numpy() == -2.0
    np.testing.assert_array_equal(
        [
            [t.numpy().item() for t in row]
            for row in rv.hessian(lambda a, b: a * b, (x, x))
        ],
        [[0.0, 1.0], [1.0, 0.0]],
    )


def test_jacobian_composition_and_series_fallback():
    x = Tensor.from_numpy(np.array([0.7, 1.2, 0.8]))
    v = Tensor.from_numpy(np.array([-0.4, 0.2, 0.1]))

    def f(a):
        return a.softmax(0).mul(a).sum()

    h = rv.hessian(f, x)
    np.testing.assert_allclose(h.numpy(), h.numpy().T, atol=1e-12)
    _, expected = rv.jvp(lambda a: rv.grad(f, a), x, v)
    np.testing.assert_allclose(h.mv(v).numpy(), expected.numpy(), atol=1e-12)
    _, ds = rv.jet(f, x, [v, x.zeros_like()])
    np.testing.assert_allclose(ds[1].numpy(), v.dot(expected).numpy(), atol=1e-12)
    _, nested = rv.jet(
        lambda t: rv.jet(lambda u: u.powf(3.0), t, [t, t])[1][1],
        scalar(2),
        [scalar(1), scalar(0)],
    )
    np.testing.assert_allclose([t.numpy().item() for t in nested], [108, 108])


@pytest.mark.skipif(not rv.cuda.is_available(), reason="requires CUDA")
def test_cuda_dense_and_taylor():
    x = Tensor([1.0, 2.0], dtype="float32").cuda()
    g = rv.hessian(lambda a: a.square().sum(), x)
    assert g.device == x.device
    np.testing.assert_allclose(g.cpu().numpy(), 2 * np.eye(2))
    _, d = rv.jet(lambda t: t.square(), x, [x, x.zeros_like()])
    np.testing.assert_allclose(d[1].cpu().numpy(), [2, 8])
