"""Shape and reduction pullbacks on strided floating inputs."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import grad, no_grad, vjp


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("axes", [None, (), 0, -1, (-2, 0), (0, 2, 1)])
def test_reduction_vjp_uses_logical_group_width(dtype, keepdim, axes):
    a = np.arange(24, dtype=dtype).reshape(2, 3, 4)
    x = Tensor.from_numpy(a).transpose(1, 2)
    a = a.swapaxes(1, 2)
    dims = (
        tuple(range(a.ndim))
        if axes is None
        else ((axes,) if isinstance(axes, int) else axes)
    )
    width = int(np.prod([a.shape[d] for d in dims]))
    for name in ("sum", "mean"):
        y, pb = vjp(lambda t, name=name: getattr(t, name)(axes, keepdim=keepdim), x)
        expected = getattr(a, name)(axis=axes, keepdims=keepdim)
        np.testing.assert_allclose(y.numpy(), expected)
        seed = np.arange(1, expected.size + 1, dtype=dtype).reshape(expected.shape)
        dx = pb(Tensor.from_numpy(seed))
        if dims and not keepdim:
            seed = np.expand_dims(seed, dims)
        reference = np.broadcast_to(seed, a.shape)
        if name == "mean":
            reference = reference / width
        assert dx.dtype == dtype
        assert dx.shape == x.shape
        np.testing.assert_allclose(dx.numpy(), reference)


def test_empty_group_and_invalid_axes_preserve_gradient_state():
    x = Tensor.zeros((2, 0, 3)).require_grad()
    with pytest.raises(RuntimeError, match="empty"):
        x.mean(-2)
    with pytest.raises(RuntimeError, match="empty"):
        x.mean((0, 1))
    with pytest.raises(ValueError):
        x.sum((1, -2))
    assert x.grad is None
    y = x.sum(1)
    np.testing.assert_array_equal(y.detach().numpy(), np.zeros((2, 3)))
    y.backward(y.ones_like())
    assert x.grad.shape == x.shape and x.grad.size == 0
    x.zero_grad()
    x.mean((0, 2)).sum().backward()
    assert x.grad.shape == x.shape and x.grad.size == 0


def test_permuted_reshape_copy_and_strided_seed():
    a = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    x = Tensor.from_numpy(a).require_grad()
    y = x.permute([-1, 0, 1])
    assert y.same_storage(x)
    z = y.reshape((-1, 3))
    assert not z.same_storage(y)
    np.testing.assert_array_equal(
        z.detach().numpy(), a.transpose(2, 0, 1).reshape(-1, 3)
    )
    seed = Tensor.from_numpy(a.reshape(3, 8)).transpose(0, 1)
    z.backward(seed)
    expected = seed.numpy().reshape(4, 2, 3).transpose(1, 2, 0)
    np.testing.assert_array_equal(x.grad.numpy(), expected)


def test_axis_conveniences_and_copy_branches():
    x = Tensor.ones((3, 4), dtype="float64").require_grad()
    y = x.movedim(0, -1).unsqueeze_dims([0, 2]).squeeze_dims([2, 0]).swap_dims(0, 1)
    z = y.view((2, 6)).unsqueeze(-1).squeeze().flatten().reshape((3, 4))
    assert z.same_storage(x)
    a, b = Tensor.copy_many_to([z, z], "cpu")
    assert not a.same_storage(b)
    value = a.force_contiguous() + b.copy_to("cpu").to_device("cpu").copy()
    seed = Tensor.from_numpy(np.arange(12, dtype="float64").reshape(3, 4))
    value.backward(seed)
    np.testing.assert_array_equal(x.grad.numpy(), 2 * seed.numpy())
    with no_grad():
        assert not x.mean().requires_grad
        assert not x.transpose(0, 1).contiguous().requires_grad
        assert not x.copy().requires_grad


def test_strided_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(3, 4, 5))
    direction = rng.normal(size=a.shape)

    def loss(t):
        return t.transpose(1, 2).reshape((3, -1)).mean(-1).square().sum()

    derivative = grad(loss)(Tensor.from_numpy(a))
    h = 1e-5
    expected = (
        loss(Tensor.from_numpy(a + h * direction)).item()
        - loss(Tensor.from_numpy(a - h * direction)).item()
    ) / (2 * h)
    np.testing.assert_allclose(
        np.vdot(derivative.numpy(), direction), expected, rtol=1e-6, atol=1e-9
    )
