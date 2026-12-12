"""The local forward sweep and reverse graph must be adjoints."""

import gc
import weakref
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import numpy as np
import pytest
from test_autograd_orders import OPS
from test_autograd_spatial_orders import CASES

from rivet import Tensor
from rivet.autograd import AutogradError, grad, jvp, linearize, vjp


@pytest.mark.parametrize("op", sorted(set(OPS) | set(CASES)))
def test_forward_reverse_identity(op):
    rng = np.random.default_rng(428)
    if op in OPS:
        f = OPS[op]
        x = Tensor.from_numpy(rng.uniform(0.2, 0.7, (3, 4))).t()
    else:
        shape, f = CASES[op]
        x = Tensor.from_numpy(rng.normal(size=shape))
    u = Tensor.from_numpy(rng.normal(size=x.shape))
    value, action = jvp(f, x, u)
    _, lin = linearize(f, x)
    measured, stats = lin.apply_with_stats(u)
    assert not stats.local_transposes and stats.basis_rows == 0
    np.testing.assert_array_equal(measured.numpy(), action.numpy())
    y, pb = vjp(f, x)
    np.testing.assert_array_equal(value.numpy(), y.numpy())
    assert action.shape == value.shape and action.dtype == value.dtype
    v = Tensor.from_numpy(np.asarray(rng.normal(size=y.shape), dtype="float64"))
    np.testing.assert_allclose(
        (action * v).sum().item(), (pb(v) * u).sum().item(), rtol=1e-10, atol=1e-11
    )
    for h in (1e-5, 1e-6):
        numeric = (f(x + u * h) - f(x - u * h)) / (2 * h)
        np.testing.assert_allclose(
            action.numpy(), numeric.numpy(), rtol=1e-5, atol=1e-7
        )


def test_reuse_does_not_capture_callback_or_tangents():
    class F:
        count = 0

        def __call__(self, x):
            self.count += 1
            return (x * x, x.sin(), x.detach().ones_like())

    f = F()
    ref = weakref.ref(f)
    x = Tensor([1.0, 2.0]).require_grad()
    _, linear = linearize(f, x)
    assert f.count == 1
    del f
    gc.collect()
    assert ref() is None
    with pytest.raises(AutogradError, match="tangent"):
        linear(Tensor(2.0))
    with ThreadPoolExecutor(max_workers=4) as workers:
        seeds = [Tensor([i, 2 * i], dtype=x.dtype) for i in range(20)]
        for seed, (a, b, c) in zip(seeds, workers.map(linear, seeds), strict=True):
            np.testing.assert_array_equal(a.numpy(), [2.0, 4.0] * seed.numpy())
            np.testing.assert_allclose(
                b.numpy(), np.cos([1.0, 2.0]) * seed.numpy(), rtol=1e-14
            )
            np.testing.assert_array_equal(c.numpy(), np.zeros(2))
    assert x.grad is None


def test_forward_over_reverse_and_reverse_over_forward():
    x = Tensor([1.2, 0.5, 1.8])
    v = Tensor([0.75, -0.5, 2.0])

    def loss(t):
        return (t.sin() * t.powf(2.5)).sum()

    _, push = jvp(grad(loss), x, v)
    pull = grad(lambda t: jvp(loss, t, v)[1])(x)
    np.testing.assert_allclose(push.numpy(), pull.numpy(), rtol=1e-13)


@pytest.mark.parametrize("op", sorted(set(OPS) | set(CASES)))
def test_forward_over_reverse_propagates_curvature(op):
    rng = np.random.default_rng(428)
    if op in OPS:
        f = OPS[op]
        x = Tensor.from_numpy(rng.uniform(0.2, 0.7, (3, 4))).t()
    else:
        shape, f = CASES[op]
        x = Tensor.from_numpy(rng.normal(size=shape))
    u = Tensor.from_numpy(rng.normal(size=x.shape))
    df = grad(lambda t: f(t).square().sum())
    _, a = jvp(df, x, u)
    b = grad(lambda t: (df(t) * u).sum())(x)
    np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=1e-10, atol=1e-10)

    def directional(t):
        return jvp(lambda z: f(z).square().sum(), t, u)[1]

    np.testing.assert_allclose(
        grad(directional)(x).numpy(), b.numpy(), rtol=1e-10, atol=1e-10
    )
    _, second = jvp(directional, x, u)
    np.testing.assert_allclose(
        second.item(), (b * u).sum().item(), rtol=1e-10, atol=1e-10
    )


@pytest.mark.parametrize("op", sorted(set(OPS) | set(CASES)))
def test_three_transform_orders_agree(op):
    rng = np.random.default_rng(428)
    if op in OPS:
        f = OPS[op]
        x = Tensor.from_numpy(rng.uniform(0.2, 0.7, (3, 4))).t()
    else:
        shape, f = CASES[op]
        x = Tensor.from_numpy(rng.normal(size=shape))
    one = Tensor(1.0, dtype="float64")

    def energy(t):
        return f(x * t).square().sum()

    def forward(fn):
        return lambda t: jvp(fn, t, one)[1]

    reference = grad(grad(grad(energy)))(one).item()
    for modes in product("FR", repeat=3):
        fn = energy
        for mode in modes:
            fn = grad(fn) if mode == "R" else forward(fn)
        assert fn(one).item() == pytest.approx(reference, rel=1e-8, abs=1e-8), modes


def test_sweep_stats_report_custom_transpose_and_joint_operations():
    from rivet.autograd import custom_vjp

    @custom_vjp
    def square(x):
        return x.square()

    square.defvjp(
        lambda t: (square(t), t), lambda t, g: (2 * t * g,), supports_higher_order=True
    )
    x = Tensor([2.0, 3.0])
    _, push = linearize(square, x)
    for _ in range(2):
        out, stats = push.apply_with_stats(x)
        assert stats.local_transposes == ["custom_vjp"]
        assert stats.basis_rows == 0
        np.testing.assert_array_equal(out.numpy(), [8.0, 18.0])
    _, push = linearize(lambda t: Tensor.cat([t, x, t], 0), x)
    out, stats = push.apply_with_stats(x)
    assert stats.direct == 1
    np.testing.assert_array_equal(out.numpy(), [2.0, 3.0, 0.0, 0.0, 2.0, 3.0])
