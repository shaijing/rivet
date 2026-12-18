import numpy as np
import pytest

import rivet as rv
from rivet import Tensor


def test_linearization_matches_finite_differences_and_adjoint():
    rng = np.random.default_rng(11)
    inputs = [rng.normal(size=s) for s in [(2, 3, 4), (4, 5), (5,)]]
    directions = [rng.normal(size=x.shape) for x in inputs]
    xs = tuple(map(Tensor.from_numpy, inputs))
    dxs = tuple(map(Tensor.from_numpy, directions))
    calls = 0

    def f(x, w, b):
        nonlocal calls
        calls += 1
        z = (x @ w + b).tanh()
        return z.softmax(-1), z.log_sum_exp(-1), z.log_softmax(-1)

    y, push = rv.linearize(f, xs)
    dy = push(dxs)
    seeds = tuple(Tensor.from_numpy(rng.normal(size=t.shape)) for t in y)
    pull = push.transpose()
    grads = pull(seeds)
    for a, b in zip(grads, pull(seeds), strict=True):
        np.testing.assert_array_equal(a.numpy(), b.numpy())
    assert calls == 1
    lhs = sum(np.vdot(a.numpy(), b.numpy()) for a, b in zip(dy, seeds, strict=True))
    rhs = sum(np.vdot(a.numpy(), b.numpy()) for a, b in zip(dxs, grads, strict=True))
    np.testing.assert_allclose(lhs, rhs, atol=1e-10)
    _, direct = rv.jvp(f, xs, dxs)

    def evaluate(h):
        return f(
            *(
                Tensor.from_numpy(x + h * d)
                for x, d in zip(inputs, directions, strict=True)
            )
        )

    h = 1e-5
    for a, b, plus, minus in zip(dy, direct, evaluate(h), evaluate(-h), strict=True):
        np.testing.assert_allclose(a.numpy(), b.numpy(), atol=1e-12)
        np.testing.assert_allclose(
            a.numpy(), (plus.numpy() - minus.numpy()) / (2 * h), atol=1e-8
        )


def test_split_join_views_and_multiple_outputs():
    x = Tensor.from_numpy(np.arange(6.0).reshape(2, 3))

    def f(a):
        first, last = a.split_with_sizes([1, 2], 1)
        y = Tensor.cat([last, first], 1).t()
        return [Tensor.stack([y, y], 0), a.narrow(1, 1, 1)]

    ys, pull = rv.vjp(f, [x])
    assert isinstance(ys, list)
    grads = pull([y.ones_like() for y in ys])
    assert isinstance(grads, list)
    np.testing.assert_array_equal(grads[0].numpy(), [[2, 3, 2], [2, 3, 2]])


def test_var_mean_pullback():
    x = Tensor.from_numpy(np.arange(6.0).reshape(2, 3))
    (var, mean), pull = rv.vjp(lambda t: t.var_mean(1, correction=0), x)
    g = pull((var.ones_like(), mean.ones_like()))
    np.testing.assert_allclose(g.numpy(), [[-1 / 3, 1 / 3, 1]] * 2)


def test_nested_grad_and_hessian_vector():
    x = Tensor.from_numpy(np.array([1.0, 2.0, -3.0]))
    d = Tensor.from_numpy(np.array([1.0, -1.0, 4.0]))

    def loss(a):
        return (a.square() * a).sum()

    value, grad = rv.value_and_grad(loss, x)
    np.testing.assert_allclose(value.numpy(), -18.0)
    np.testing.assert_allclose(grad.numpy(), [3, 12, 27])
    _, hv = rv.jvp(lambda a: rv.grad(loss, a), x, d)
    np.testing.assert_allclose(hv.numpy(), [6, -12, -72])
    g = rv.grad(lambda a: rv.grad(loss, a).sum(), x)
    np.testing.assert_allclose(g.numpy(), [6, 12, -18])


def test_callback_failure_cleanup_and_validation():
    x = Tensor([1.0, 2.0])
    captured = []

    def fail(a):
        captured.append(a)
        raise KeyError("callback")

    with pytest.raises(KeyError, match="callback"):
        rv.vjp(fail, x)
    with pytest.raises((ValueError, RuntimeError), match="tracer"):
        captured[0].square()
    with pytest.raises(ValueError, match="structure"):
        rv.jvp(lambda a: a, (x,), x)
    with pytest.raises(ValueError, match="scalar"):
        rv.grad(lambda a: a, x)
    np.testing.assert_array_equal(rv.grad(lambda a: a.max(), x).numpy(), [0, 1])
    _, pull = rv.vjp(lambda a: (a, a, x), x)
    with pytest.raises(ValueError):
        pull((x,))
    np.testing.assert_allclose(pull((x, x, x)).numpy(), [2, 4])


@pytest.mark.skipif(not rv.cuda.is_available(), reason="requires CUDA")
def test_cuda_grad():
    x = Tensor([1.0, -2.0, 3.0], dtype="float32").cuda()
    g = rv.grad(lambda t: t.square().sum(), x)
    assert g.device == x.device
    np.testing.assert_allclose(g.cpu().numpy(), [2, -4, 6])


def test_linear_scans_and_piecewise_derivatives():
    x = Tensor.from_numpy(np.array([-3.0, 0.0, 4.0]))
    g = rv.grad(lambda a: a.cumsum(0).sum(), x)
    np.testing.assert_array_equal(g.numpy(), [3.0, 2.0, 1.0])
    g = rv.grad(lambda a: a.repeat([2]).flip([0]).sum(), x)
    np.testing.assert_array_equal(g.numpy(), [2.0, 2.0, 2.0])
    g = rv.grad(lambda a: a.gt(0.0).where_cond(a, a.neg()).sum(), x)
    np.testing.assert_array_equal(g.numpy(), [-1.0, -1.0, 1.0])
    g = rv.grad(lambda a: a.norm(), x)
    np.testing.assert_allclose(g.numpy(), [-0.6, 0.0, 0.8])
    g = rv.grad(lambda a: a.norm(), x.zeros_like())
    np.testing.assert_array_equal(g.numpy(), [0.0, 0.0, 0.0])


@pytest.mark.parametrize(
    "name",
    [
        "exp",
        "expm1",
        "log",
        "log1p",
        "recip",
        "sqrt",
        "rsqrt",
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
        "softplus",
        "silu",
        "erf",
        "abs",
        "relu",
        "gelu_erf",
        "gelu",
        "deg2rad",
        "rad2deg",
        "leaky_relu",
    ],
)
def test_unary_pullback_against_central_difference(name):
    x = np.array([1.4, 2.2]) if name == "acosh" else np.array([0.31, 0.8])

    def f(t):
        return getattr(t, name)()

    g = rv.grad(lambda t: f(t).sum(), Tensor.from_numpy(x))
    h = 1e-5
    plus = f(Tensor.from_numpy(x + h)).numpy()
    minus = f(Tensor.from_numpy(x - h)).numpy()
    np.testing.assert_allclose(g.numpy(), (plus - minus) / (2 * h), rtol=1e-6)
