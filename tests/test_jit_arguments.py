"""Value-independent scalar JIT arguments and explicit specialization."""

import numpy as np
import pytest

import rivet as rv


def test_dynamic_scalars_and_cache_diagnostics():
    client = rv.XlaClient.cpu()
    seen = []

    @client.jit
    def affine(x, scale, bias):
        seen.append((scale.shape, bias.shape))
        return x * scale + bias

    x = rv.Tensor.ones((3,))
    for scale, bias in [(2.0, 1), (0.5, 4), (-1.0, 7)]:
        y = affine(x, scale, bias)
        assert y.dtype == "float32"
        np.testing.assert_array_equal(y.numpy(), np.full(3, scale + bias))
    assert seen == [((), ())]
    assert affine.cache_info().last_miss == "cold"
    assert client.cache_info().compilations == 1
    affine(rv.Tensor.ones((4,)), 1.0, 0)
    assert affine.cache_info().last_miss == "shape"
    affine(rv.Tensor.ones((4,), dtype="float64"), 1.0, 0)
    assert affine.cache_info().last_miss == "dtype"
    affine.clear_cache()
    assert affine.cache_info().last_miss is None
    assert affine.cache_info().compilations == 0


def test_static_argnums_and_static_argnames():
    @rv.jit(static_argnums=-1, static_argnames="negate")
    def step(x, factor, count, *, negate=False):
        for _ in range(count):
            x = x * factor
        return -x if negate else x

    x = rv.Tensor.ones((2,))
    np.testing.assert_array_equal(step(x, 2, 2, negate=False).numpy(), [4, 4])
    np.testing.assert_array_equal(
        step(x=x, count=2, factor=3, negate=False).numpy(), [9, 9]
    )
    assert step.cache_info().hits == 1
    np.testing.assert_array_equal(step(x, 3, 1, negate=True).numpy(), [-3, -3])
    assert step.cache_info().last_miss == "static_argument"

    fold = rv.XlaClient.cpu().jit(
        lambda x, shape: x.reshape(shape), static_argnums=(1,)
    )
    assert fold(x, (2, 1)).shape == (2, 1)
    with pytest.raises(TypeError, match="immutable"):
        fold(x, [2, 1])
    with pytest.raises(ValueError, match="static"):
        fold(x, x)


def test_weak_numbers_promote_at_use_site():
    @rv.jit
    def apply(x, y, n):
        return x + n, n * y, n

    x = rv.Tensor.ones((2,), dtype="float32")
    y = rv.Tensor.ones((3,), dtype="int32")
    a, b, c = apply(x, y, 5)
    assert (a.dtype, b.dtype, c.dtype) == ("float32", "int32", "int64")
    np.testing.assert_array_equal(a.numpy(), [6, 6])
    np.testing.assert_array_equal(b.numpy(), [5, 5, 5])
    assert c.shape == () and c.numpy() == 5
    assert rv.jit(lambda x: x * x)(4).numpy() == 16


def test_weak_scalars_cross_nested_jit_boundaries():
    @rv.jit
    def inner(x, n):
        return x * n

    @rv.jit
    def outer(x, n):
        return inner(x, n)

    x = rv.Tensor.ones((2,))
    np.testing.assert_array_equal(outer(x, 3).numpy(), [3, 3])
    np.testing.assert_array_equal(outer(x=x, n=7).numpy(), [7, 7])
    assert outer.cache_info().misses == 1


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_dynamic_number_bounds_and_weak_captures(device):
    if device != "cpu" and not rv.XlaClient.cuda_device_count():
        pytest.skip("requires PJRT CUDA")
    seen = []

    @rv.jit(static_argnames=("max_steps",))
    def iterate(x, stop, factor, *, max_steps):
        def body(i, carry):
            seen.append(i.shape)
            return carry * factor

        final = rv.fori_loop(0, stop, body, x, max_steps=max_steps)
        return {"value": final, "initial": (x,)}

    x = rv.Tensor.ones((2,), device=device)
    for stop, factor in [(0, 0.5), (2, 1.5), (4, 2.0)]:
        before = rv.XlaClient.thread_execute_count()
        out = iterate(x, stop=stop, factor=factor, max_steps=5)
        assert rv.XlaClient.thread_execute_count() == before + 1
        assert out["value"].dtype == "float32"
        np.testing.assert_array_equal(out["value"].cpu().numpy(), [factor**stop] * 2)
    assert seen == [()]
    assert iterate.cache_info().misses == 1


def test_static_length_scan_dynamic_weak_factor():
    @rv.jit(static_argnums=1)
    def step(x, count, *, factor):
        return rv.scan(lambda c, _: (c + factor, c), x, length=count)

    x = rv.Tensor.ones((2,))
    for steps, factor in [(2, 0.5), (2, 1.5), (4, -0.5)]:
        value, history = step(x, count=steps, factor=factor)
        np.testing.assert_array_equal(value.numpy(), [1 + steps * factor] * 2)
        assert history.shape == (steps, 2)
    assert step.cache_info().misses == 2
    assert step.cache_info().last_miss == "static_argument"


def test_weak_scalar_expressions_preserve_array_precision():
    x = rv.Tensor.ones((3,))
    f = rv.jit(lambda x, n: (x * (-n), x * n.square(), x * (n + 1.0)))
    for y, expected in zip(f(x, 1.5), (-1.5, 2.25, 2.5), strict=True):
        assert y.dtype == "float32"
        np.testing.assert_array_equal(y.numpy(), [expected] * 3)
    weighted = rv.jit(lambda x, n: x * (n * 0.5))
    np.testing.assert_array_equal(weighted(x, 3).numpy(), [1.5] * 3)


def test_nested_jit_restores_weak_outputs_on_cache_hit():
    inner = rv.jit(lambda m, n: m + n)
    outer = rv.jit(lambda x, m, n: x * inner(m, n))
    assert inner(2, 1.5).numpy() == 3.5
    for length in (2, 4):
        y = outer(rv.Tensor.ones((length,)), 1, 0.5)
        assert y.dtype == "float32"
        np.testing.assert_array_equal(y.numpy(), [1.5] * length)
    assert inner.cache_info().hits == 2
