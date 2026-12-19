import numpy as np
import pytest

import rivet as rv


def test_arbitrary_axes_mixed_inputs_outputs_and_jit():
    x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    y = np.arange(24, dtype=np.float32).reshape(2, 4, 3)
    bias = np.arange(4, dtype=np.float32)
    args = tuple(map(rv.Tensor.from_numpy, (x, y, bias)))
    calls = []

    def f(a, b, c):
        calls.append((a.shape, b.shape, c.shape))
        return (a + b + c, c, c)

    mapped = rv.vmap(f, in_axes=(1, -1, None), out_axes=(-1, None, 1), axis_size=3)
    for call in (mapped, rv.jit(mapped)):
        result, shared, repeated = call(*args)
        np.testing.assert_array_equal(
            result.numpy(), x.swapaxes(1, 2) + y + bias[:, None]
        )
        np.testing.assert_array_equal(shared.numpy(), bias)
        np.testing.assert_array_equal(repeated.numpy(), np.repeat(bias[:, None], 3, 1))
    assert calls == [((2, 4), (2, 4), (4,))] * 2


def test_unmapped_and_zero_size():
    x = rv.Tensor.ones((2, 4))
    f = rv.vmap(lambda t: [t, t], None, [None, -2], axis_size=3)
    out = f(x)
    assert isinstance(out, list)
    assert [t.shape for t in out] == [(2, 4), (2, 3, 4)]
    assert rv.vmap(lambda: x, axis_size=0)().shape == (0, 2, 4)
    empty = rv.Tensor.ones((2, 0, 4))
    assert rv.vmap(lambda t: t.square(), 1, -1)(empty).shape == (2, 4, 0)


def test_nested_mixed_axes_and_outer_capture():
    a = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    b = np.arange(8, dtype=np.float32).reshape(2, 4)
    inner = rv.vmap(lambda x, bias: x + bias, (0, None), -1)
    outer = rv.vmap(inner, (0, 0), 1)
    for f in (outer, rv.jit(outer)):
        y = f(rv.Tensor.from_numpy(a), rv.Tensor.from_numpy(b))
        np.testing.assert_array_equal(y.numpy(), (a + b[:, None]).transpose(2, 0, 1))


def test_callback_error_and_axis_validation():
    x = rv.Tensor.ones((2, 3))
    for options in (
        {"in_axes": None},
        {"in_axes": (0, None)},
        {"in_axes": -3},
        {"out_axes": [1, 2]},
        {"out_axes": 2},
        {"out_axes": None},
        {"axis_size": 3},
    ):
        with pytest.raises(ValueError):
            rv.vmap(lambda t: t, **options)(x)
    with pytest.raises(ValueError, match="same size"):
        rv.vmap(lambda a, b: a + b, (0, 1))(x, x)

    def fail(t):
        raise LookupError("test callback")

    with pytest.raises(LookupError, match="test callback"):
        rv.vmap(fail)(x)
    assert rv.TransformContext.depth() == 0


def test_vmap_with_ad():
    x = rv.Tensor.ones((2, 3))
    f = rv.vmap(lambda t: t.square(), 1, 0)
    np.testing.assert_array_equal(rv.jvp(f, x, x)[1].numpy(), np.full((3, 2), 2))
    np.testing.assert_array_equal(rv.jet(f, x, [x])[1][0].numpy(), np.full((3, 2), 2))
    np.testing.assert_array_equal(
        rv.grad(lambda t: f(t).sum(), x).numpy(), np.full((2, 3), 2)
    )
