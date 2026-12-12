"""Verified scalar transpose compositions and non-scalar selection maps."""

import numpy as np
import pytest

from rivet import Tensor
from rivet import autograd as ad


def power(x):
    return x**7


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    "op",
    [
        "grad",
        "value_and_grad",
        "jacfwd",
        "jacrev",
        "jacobian",
        "jvp",
        "vjp",
        "linearize",
        "linear_transpose",
        "hessian",
        "vmap",
        "jit",
        "checkpoint",
    ],
)
def test_outer_linear_transpose_checks_the_inner_program(op, dtype):
    z = 1.25
    slope = 7 * z**6
    if op in ("grad", "jacfwd", "jacrev", "jacobian"):
        f = getattr(ad, op)(power)
        slope = 42 * z**5
    elif op == "value_and_grad":
        f = lambda x: sum(ad.value_and_grad(power)(x))
        slope += 42 * z**5
    elif op == "jvp":
        f = lambda x: ad.jvp(power, x, 2 * x)[1]
        slope = 98 * z**6
    elif op == "vjp":
        f = lambda x: ad.vjp(power, x)[1](x * x)
        slope = 56 * z**7
    elif op == "linearize":
        f = lambda x: ad.linearize(power, x)[1](-x)
        slope = -49 * z**6
    elif op == "linear_transpose":
        f = lambda x: ad.linear_transpose(ad.linearize(power, x)[1])(x)[0]
        slope = 49 * z**6
    elif op == "hessian":
        f = ad.hessian(power)
        slope = 210 * z**4
    elif op == "vmap":
        f = lambda x: ad.vmap(power)(x.reshape((1,))).sum()
    elif op == "jit":
        f = ad.jit(power)
    else:
        f = lambda x: ad.checkpoint(power, x)
    t = Tensor(z, dtype=dtype)
    _, linear = ad.linearize(f, t)
    frozen = ad.linear_transpose(linear)
    for seed in [z, -2.0]:
        s = Tensor(seed, dtype=dtype)
        assert frozen(s)[0].item() == pytest.approx(slope * seed, rel=2e-6)
        assert frozen.transpose()(s).item() == pytest.approx(slope * seed, rel=2e-6)


def test_weighted_scale_retains_inner_seed_and_higher_history():
    x = Tensor(2.0)
    s = Tensor(3.0)
    _, p = ad.linearize(lambda t, w: ad.vjp(power, t)[1](w), x, s)
    assert [v.item() for v in p.verified().transpose()(Tensor(1.0))] == [4032, 448]

    def frozen_second(z):
        return ad.linear_transpose(ad.linearize(ad.grad(power), z)[1])(Tensor(1.0))[0]

    assert ad.grad(frozen_second)(x).item() == 3360


@pytest.mark.parametrize(
    "index",
    [
        (slice(None, None, -1), slice(0, None, 2)),
        (slice(None), 1),
        (2, slice(None)),
        (slice(1, 1), slice(None)),
    ],
)
def test_frozen_slice_restores_the_full_logical_shape(index):
    data = np.arange(12, dtype=np.float64).reshape(4, 3)
    x = Tensor.from_numpy(data).t()
    _, p = ad.linearize(lambda t: t[index], x)
    direct = p.verified()
    np.testing.assert_array_equal(direct(x).numpy(), data.T[index])
    expected = np.zeros_like(data.T)
    expected[index] = data.T[index]
    np.testing.assert_array_equal(direct.transpose()(x[index])[0].numpy(), expected)


def test_checkpoint_replays_once_on_freeze_and_not_for_each_seed():
    calls = []

    def body(z):
        calls.append(1)
        return z**7

    x = Tensor(2.0)
    _, push = ad.linearize(lambda t: ad.checkpoint(body, t), x)
    assert len(calls) == 1
    frozen = push.verified()
    assert len(calls) == 2
    for n in [2.0, 3.0]:
        assert frozen(Tensor(n)).item() == n * 448
        assert frozen.transpose()(Tensor(n))[0].item() == n * 448
    assert len(calls) == 2


def test_jit_shared_primals_and_inactive_partials():
    f = ad.jit(lambda t, b: (t**b, t + b))
    x = Tensor(-3.0)
    b = Tensor(2.0)
    _, linear = ad.linearize(lambda t: f(t, b), x)
    out = linear.verified().transpose()((Tensor(2.0), Tensor(3.0)))
    assert out[0].item() == -9
