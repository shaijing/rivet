import numpy as np
import pytest

import rivet as rv


def test_static_batch_registration_and_validation():
    assert rv.Primitive("sin").batch_kind == "elementwise"
    assert rv.Primitive("broadcast_add").batch_kind == "broadcasting"
    assert rv.Primitive("dynamic_slice").batch_kind == "unsupported"
    x = rv.Tensor.ones((3, 2))

    def run():
        t = x.as_batch_tracer(1)
        assert t.shape == (3,)
        assert t.batch_dim == 1
        assert t.square().batch_dim == 1
        with pytest.raises(ValueError, match="same size"):
            x.as_batch_tracer(0)
        with pytest.raises((RuntimeError, ValueError), match="no batching rule"):
            t.flatten_all()
        return t

    escaped = rv.TransformContext.scope("vmap", run)
    with pytest.raises(RuntimeError, match="inactive transform"):
        escaped.neg()


def test_batch_tracer_under_jit_and_ad():
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    x = rv.Tensor.from_numpy(data)
    bias = rv.Tensor.from_numpy(np.arange(4, dtype=np.float32))

    def mapped(x, bias):
        def run():
            t = x.as_batch_tracer(1)
            y = t.square() + bias
            assert y.batch_dim == 0
            assert y.shape == (2, 4)
            return y.primal()

        return rv.TransformContext.scope("vmap", run)

    expected = (data**2 + np.arange(4)).swapaxes(0, 1)
    for f in (mapped, rv.jit(mapped)):
        np.testing.assert_array_equal(f(x, bias).numpy(), expected)
    grad = rv.grad(lambda v: mapped(v, bias).sum(), x)
    np.testing.assert_array_equal(grad.numpy(), 2 * data)


@pytest.mark.parametrize("size", [0, 3])
def test_mapped_scalar_broadcast_and_empty_axis(size):
    data = np.arange(size, dtype=np.float32)
    x = rv.Tensor.from_numpy(data)
    shared = rv.Tensor.ones((2, 3))

    def run():
        scalar = x.as_batch_tracer(0)
        assert scalar.shape == ()
        return (scalar + shared).primal()

    result = rv.TransformContext.scope("vmap", run)
    np.testing.assert_array_equal(result.numpy(), data[:, None, None] + np.ones((2, 3)))


def test_forward_transforms_through_batch_rule():
    x = rv.Tensor.ones((3, 4))

    def mapped(x):
        return rv.TransformContext.scope(
            "vmap", lambda: x.as_batch_tracer(0).square().primal()
        )

    expected = np.full((3, 4), 2.0)
    np.testing.assert_array_equal(rv.jvp(mapped, x, x)[1].numpy(), expected)
    np.testing.assert_array_equal(rv.jet(mapped, x, [x])[1][0].numpy(), expected)
