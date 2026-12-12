"""Masks select logical values, including through broadcast and transposed views."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import grad, vjp


@pytest.mark.parametrize("op", ["mask_select", "masked_sum", "masked_mean"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_mask_broadcast_strides_and_empty(op, dtype):
    x = Tensor([[1.0, np.nan, 3.0]], dtype=dtype)
    mask = Tensor([[0, 2], [0, 0], [1, 7]], dtype="uint8").t()
    f = getattr(Tensor, op)
    if op == "mask_select":
        y, pb = vjp(lambda t: f(t, mask), x)
        np.testing.assert_array_equal(y.numpy(), [3.0, 1.0, 3.0])
        seed = Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=dtype)[::2]
        np.testing.assert_array_equal(pb(seed).numpy(), [[3.0, 0.0, 6.0]])
    else:
        y, pb = vjp(lambda t: f(t, mask, dim=1), x)
        expected = [3.0, 4.0] if op == "masked_sum" else [3.0, 2.0]
        np.testing.assert_array_equal(y.numpy(), expected)
        seed = Tensor([2.0, 4.0], dtype=dtype)
        share = 4.0 if op == "masked_sum" else 2.0
        np.testing.assert_array_equal(pb(seed).numpy(), [[share, 0.0, 2.0 + share]])
    for shape in ((0, 3), (2, 3)):
        empty = Tensor.zeros(shape, dtype="uint8")
        dx = grad(lambda t, empty=empty: f(t, empty).sum())(x)
        np.testing.assert_array_equal(dx.numpy(), np.zeros(x.shape))


@pytest.mark.parametrize("op", ["mask_select", "masked_sum", "masked_mean"])
def test_masked_hessian_and_seed_only(op):
    x = Tensor.from_numpy(np.arange(12, dtype=float).reshape(4, 3)).t()
    m = Tensor([[0], [1], [1]], dtype="uint8")
    h = x + 1.0

    def f(t):
        if op == "mask_select":
            return t.mask_select(m)
        return getattr(t, op)(m, (-1,), keepdim=True)

    df = grad(lambda t: f(t).square().sum())
    np.testing.assert_array_equal(
        grad(lambda t: (df(t) * h).sum())(x).numpy(), df(h).numpy()
    )
    dg = grad(lambda g: (vjp(f, x)[1](g) * h).sum())(f(x))
    np.testing.assert_array_equal(dg.numpy(), f(h).numpy())
    if op != "mask_select":
        actual = vjp(f, x)[1](Tensor([[np.nan], [1.0], [2.0]], dtype=x.dtype))
        np.testing.assert_array_equal(actual.numpy()[0], np.zeros(4))


@pytest.mark.parametrize("framework", ["jax", "torch"])
@pytest.mark.parametrize("op", ["mask_select", "masked_sum", "masked_mean"])
def test_mask_reference(op, framework):
    raw = np.array([[2.0, -1.0, 0.5], [7.0, 0.0, 3.0]])
    flags = np.array([[True, False, True], [False, False, False]])
    x = Tensor.from_numpy(raw)
    m = Tensor.from_numpy(flags.astype("uint8"))

    def energy(t):
        values = t.mask_select(m) if op == "mask_select" else getattr(t, op)(m, 1)
        return values.square().sum()

    def reference(t, lib, mask):
        if op == "mask_select":
            values = t[mask]
        else:
            values = lib.where(mask, t, 0.0).sum(1)
            if op == "masked_mean":
                count = mask.sum(1)
                values = values / lib.maximum(count, lib.ones_like(count))
        return (values**2).sum()

    h = x * 0.375
    actual = grad(energy)(x)
    hv = grad(lambda z: (grad(energy)(z) * h).sum())(x)
    if framework == "torch":
        torch = pytest.importorskip("torch")
        a = torch.tensor(raw, requires_grad=True)
        (dx,) = torch.autograd.grad(
            reference(a, torch, torch.tensor(flags)), a, create_graph=True
        )
        (d2,) = torch.autograd.grad((dx * torch.tensor(h.numpy())).sum(), a)
        expected = dx.detach().numpy(), d2.numpy()
    else:
        jax = pytest.importorskip("jax")
        import jax.numpy as jnp

        x64 = (
            jax.enable_x64
            if hasattr(jax, "enable_x64")
            else jax.experimental.enable_x64
        )
        with x64():
            df = jax.grad(lambda a: reference(a, jnp, jnp.asarray(flags)))
            expected = jax.jvp(df, (jnp.asarray(raw),), (jnp.asarray(h.numpy()),))
    for result, ref in zip((actual, hv), expected, strict=True):
        np.testing.assert_allclose(result.numpy(), ref, rtol=1e-13, atol=0)
