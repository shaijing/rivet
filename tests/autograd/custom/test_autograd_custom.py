"""Custom derivative contracts, transpose identities and callback lifetimes."""

import gc
import traceback
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import (
    AutogradError,
    custom_jvp,
    custom_vjp,
    grad,
    hessian,
    is_grad_enabled,
    jacfwd,
    jacrev,
    jvp,
    linearize,
    no_grad,
    vjp,
)


def test_structured_reverse_once_per_sweep_despite_shared_roots():
    calls = []

    @custom_vjp
    def pair(x, y):
        return {"products": [x * y], "sum": x + y}

    def fwd(x, y):
        calls.append("forward")
        return pair(x, y), {"x": x, "y": y, "metadata": (1, "saved", None)}

    def bwd(saved, g):
        calls.append("backward")
        assert saved["metadata"] == (1, "saved", None)
        u = g["products"][0]
        return u * saved["y"] + g["sum"], u * saved["x"] + g["sum"]

    pair.defvjp(fwd, bwd)
    x, y = Tensor(2.0).require_grad(), Tensor(3.0).require_grad()
    result, pb = vjp(pair, x, y)
    assert result["sum"].item() == 5
    for i in range(3):
        dx, dy = pb({"sum": Tensor(1.0), "products": [Tensor(float(i))]})
        assert (dx.item(), dy.item()) == (3 * i + 1, 2 * i + 1)
    assert calls == ["forward"] + ["backward"] * 3
    value = pair(x, x)["products"][0]
    (value + value).backward()
    assert x.grad.item() == 8 and y.grad is None
    assert calls[-2:] == ["forward", "backward"]
    with no_grad():
        assert not pair(x, y)["sum"].requires_grad
    assert calls.count("forward") == 2


def test_optional_gradient_mixed_dtype_and_unselected_outputs():
    @custom_vjp
    def identity(x, y):
        return x, y

    def bwd(saved, seed):
        gx, gy = seed
        assert gx.dtype == "float32" and gy.dtype == "float64"
        assert gy.item() == 0.0
        return gx, None

    identity.defvjp(lambda x, y: (identity(x, y), None), bwd)
    x = Tensor([1.0, 2.0], dtype="float32")
    y = Tensor(2.0, dtype="float64")
    gx, gy = grad(lambda a, b: identity(a, b)[0].sum(), (0, 1))(x, y)
    np.testing.assert_array_equal(gx.numpy(), [1.0, 1.0])
    assert gy.item() == 0.0
    empty = Tensor.zeros((0, 2), dtype="float32")
    assert grad(lambda t: identity(t, y)[0].sum())(empty).shape == empty.shape


@pytest.mark.parametrize(
    "bad",
    [
        lambda g: (),
        lambda g: (g, g, g),
        lambda g: (g, Tensor([1.0])),
        lambda g: (g, Tensor(1.0, dtype="float32")),
    ],
)
def test_validation_checks_every_position_without_partial_commit(bad):
    @custom_vjp
    def pair(x, y):
        return x + y

    pair.defvjp(lambda a, b: (pair(a, b), None), lambda saved, g: bad(g))
    x, y = Tensor(2.0).require_grad(), Tensor(3.0).require_grad()
    x.backward()
    with pytest.raises(AutogradError) as caught:
        (pair(x, y) + x.square()).backward()
    assert caught.value.kind == "SeedMismatch" and caught.value.op == "custom_vjp"
    assert x.grad.item() == 1.0 and y.grad is None
    # Even an unselected operand must have a valid gradient if supplied.
    with pytest.raises(AutogradError):
        grad(pair, 0)(x, y)


@pytest.mark.parametrize("stage", ["forward", "backward"])
def test_original_callback_exception_recovery(stage):
    error = LookupError(stage)
    state = [True]

    @custom_vjp
    def square(x):
        return x.square()

    def fwd(x):
        if stage == "forward" and state.pop():
            raise error
        return square(x), x

    def bwd(x, g):
        if stage == "backward" and state.pop():
            raise error
        return (2 * x * g,)

    square.defvjp(fwd, bwd)
    x = Tensor(3.0)
    with no_grad():
        with pytest.raises(LookupError) as caught:
            grad(square)(x)
        assert caught.value is error
        assert traceback.extract_tb(error.__traceback__)[-1].name == (
            "fwd" if stage == "forward" else "bwd"
        )
        assert not is_grad_enabled()
        state.append(False)
        assert grad(square)(x).item() == 6.0
    assert is_grad_enabled()


def test_custom_reverse_declared_second_order_and_mixed_seed_projection():
    @custom_vjp
    def square(x):
        return x.square()

    def fwd(x):
        return square(x), x

    def backward(x, g):
        return (3 * x * g,)

    square.defvjp(fwd, backward)
    x = Tensor(2.0)
    assert grad(square)(x).item() == 6.0
    for f in (grad(grad(square)), jacfwd(square)):
        with pytest.raises(AutogradError) as caught:
            f(x)
        assert caught.value.kind == "HigherOrderUnsupported"
    square.defvjp(fwd, backward, supports_higher_order=True)
    assert grad(grad(square))(x).item() == 3.0
    assert hessian(square)(x).item() == 3.0
    assert jacrev(square)(x).item() == jacfwd(square)(x).item() == 6.0
    assert grad(lambda a: grad(lambda z: square(z) * a)(x))(Tensor(5.0)).item() == 6.0


def test_frozen_residual_and_callback_lifetime_across_threads():
    class Reverse:
        def __call__(self, saved, g):
            return (saved["t"][0] * g,)

    def make(x):
        saved = {}

        @custom_vjp
        def f(t):
            return t.square()

        def fwd(t):
            saved["t"] = [t]
            return f(t), saved

        backward = Reverse()
        ref = weakref.ref(backward)
        f.defvjp(fwd, backward)
        _, pb = vjp(f, x)
        saved["t"].clear()
        return pb, ref

    x = Tensor(2.0)
    pb, ref = make(x)
    gc.collect()
    assert ref() is not None and not x.is_uniquely_owned()
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(pb, [Tensor(float(i)) for i in range(12)]))
    assert [g.item() for g in results] == [2 * i for i in range(12)]
    del pb
    gc.collect()
    assert ref() is None and x.is_uniquely_owned()


def test_jvp_custom_transpose_and_linearity():
    @custom_jvp
    def pair(x, y):
        return (x * y, x + y)

    @pair.defjvp
    def tangent(primals, directions):
        x, y = primals
        u, v = directions
        # A deliberately modified derivative in both output positions.
        return pair(x, y), (3 * y * u + 2 * x * v, 4 * u - v)

    x, y = Tensor(2.0), Tensor(3.0)
    _, linear = linearize(pair, x, y)
    u, v = Tensor(5.0), Tensor(-2.0)
    assert [d.item() for d in linear(u, v)] == [37.0, 22.0]
    assert [d.item() for d in linear(Tensor(0.0), Tensor(0.0))] == [0.0, 0.0]
    s, t = Tensor(-1.0), Tensor(3.0)
    _, pb = vjp(pair, x, y)
    dx, dy = pb((s, t))
    assert (dx.item(), dy.item()) == (3.0, -7.0)
    du, dv = jvp(pair, (x, y), (u, v))[1]
    assert (s * du + t * dv).item() == (dx * u + dy * v).item()
    assert grad(lambda z: grad(lambda a: pair(a, z)[0])(x))(y).item() == 3.0


@pytest.mark.parametrize(
    "bad",
    [
        lambda d: d.square(),
        lambda d: d.relu(),
        lambda d: d + 1.0,
        lambda d: d.detach(),
        lambda d: Tensor.ones((2,), dtype="float64"),
        lambda d: Tensor(1.0, dtype="float32"),
    ],
)
def test_invalid_tangent_rule_is_rejected(bad):
    @custom_jvp
    def f(t):
        return t

    @f.defjvp
    def rule(xs, ds):
        return xs[0], bad(ds[0])

    with pytest.raises(AutogradError) as caught:
        jvp(f, Tensor(2.0), Tensor(3.0))
    assert caught.value.kind == "SeedMismatch"


@pytest.mark.parametrize("framework", ["torch", "jax"])
def test_smooth_custom_derivative_reference(framework):
    @custom_jvp
    def cube(x):
        return x * x * x

    @cube.defjvp
    def rule(xs, ds):
        x = xs[0]
        return cube(x), 3 * x.square() * ds[0]

    rng = np.random.default_rng(30)
    data, direction = (rng.normal(size=(3, 4)).T for _ in range(2))
    x, v = (Tensor.from_numpy(a.T).t() for a in (data, direction))
    value, tangent = jvp(cube, x, v)
    df = grad(lambda t: cube(t).sum())
    hv = grad(lambda t: (df(t) * v).sum())(x)
    for h in (1e-5, 1e-6):
        np.testing.assert_allclose(
            tangent.numpy(),
            ((cube(x + h * v) - cube(x - h * v)) / (2 * h)).numpy(),
            rtol=1e-6,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            hv.numpy(),
            ((df(x + h * v) - df(x - h * v)) / (2 * h)).numpy(),
            rtol=1e-6,
            atol=1e-7,
        )
    if framework == "torch":
        torch = pytest.importorskip("torch")
        tx = torch.tensor(data, requires_grad=True)
        (g,) = torch.autograd.grad((tx**3).sum(), tx, create_graph=True)
        (second,) = torch.autograd.grad(g, tx, torch.tensor(direction))
        expected = tx.detach().numpy() ** 3, g.detach().numpy(), second.numpy()
    else:
        jax = pytest.importorskip("jax")
        x64 = (
            jax.enable_x64
            if hasattr(jax, "enable_x64")
            else jax.experimental.enable_x64
        )
        with x64():
            g, second = jax.jvp(jax.grad(lambda a: (a**3).sum()), (data,), (direction,))
            expected = data**3, np.asarray(g), np.asarray(second)
    for result, target in zip((value, df(x), hv), expected, strict=True):
        np.testing.assert_allclose(result.numpy(), target, atol=1e-10, rtol=1e-10)
