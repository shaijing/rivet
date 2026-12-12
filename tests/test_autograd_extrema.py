"""Selection rules distinguish reductions, paired extrema and clipping."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import grad, vjp


@pytest.mark.parametrize("op", ["max", "min"])
@pytest.mark.parametrize("keep", [True, False])
def test_equal_extrema_and_nan_reductions(op, keep):
    data = np.array(
        [[[2.0, 3.0, 3.0], [1.0, np.nan, np.nan]], [[3.0, 1.0, 3.0], [0.0, 1.0, 2.0]]]
    )
    if op == "min":
        data = -data
    x = Tensor.from_numpy(data).transpose(0, 2)
    f = lambda t: getattr(t, op)((0, -1), keepdim=keep)
    y, pb = vjp(f, x)
    assert y.shape == ((1, 2, 1) if keep else (2,))
    g = Tensor([4.0, 6.0], dtype=x.dtype).reshape(y.shape)
    expected = np.array([[[0, 1, 1], [0, 3, 3]], [[1, 0, 1], [0, 0, 0]]])
    np.testing.assert_array_equal(pb(g).numpy(), expected.transpose(2, 1, 0))
    assert grad(lambda z: getattr(z, op)())(Tensor(2.0)).item() == 1


@pytest.mark.parametrize("op", ["maximum", "minimum"])
def test_pair_broadcast_nan_and_alias(op):
    x = Tensor([[1.0], [np.nan]])
    y = Tensor([1.0, np.nan])
    f = lambda a, b: getattr(a, op)(b).sum()
    dx, dy = grad(f, (0, 1))(x, y)
    np.testing.assert_array_equal(dx.numpy(), [[1.5], [0.5]])
    np.testing.assert_array_equal(dy.numpy(), [1.5, 0.5])
    np.testing.assert_array_equal(grad(lambda a: f(a, a))(y).numpy(), [1, 1])


def test_clamp_tensor_bounds_and_ties():
    x = Tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
    lo, hi = Tensor(-1.0), Tensor([1.0])
    dx, dl, dh = grad(lambda a, b, c: a.clamp(b, c).sum(), (0, 1, 2))(x, lo, hi)
    np.testing.assert_array_equal(dx.numpy(), [0, 1, 1, 1, 0])
    assert dl.item() == 1 and dh.numpy().tolist() == [1]
    for f, expected in [
        (lambda a: a.maximum(-1.0), [0, 0.5, 1, 1, 1]),
        (lambda a: a.clamp_min(-1.0), [0, 1, 1, 1, 1]),
        (lambda a: a.clamp_max(1.0), [1, 1, 1, 1, 0]),
        (lambda a: a.clamp(None, hi), [1, 1, 1, 1, 0]),
        (lambda a: a.clamp(lo, 1.0), [0, 1, 1, 1, 0]),
        (lambda a: a.clamp(1.0, -1.0), [0] * 5),
    ]:
        np.testing.assert_array_equal(
            grad(lambda t, f=f: f(t).sum())(x).numpy(), expected
        )


@pytest.mark.parametrize("framework", ["torch", "jax"])
def test_extrema_reference(framework):
    data = np.array([[-1.4, 0.1, 0.1], [0.7, -2.0, 3.0]])
    x = Tensor.from_numpy(data)

    def energy(t):
        return t.max(1).sum() + t.minimum(0.7).sum() + t.clamp(-1.0, 1.0).square().sum()

    actual = grad(energy)(x).numpy()
    if framework == "torch":
        torch = pytest.importorskip("torch")
        a = torch.tensor(data, requires_grad=True)
        loss = (
            a.amax(1).sum()
            + torch.minimum(a, a.new_tensor(0.7)).sum()
            + a.clamp(-1, 1).square().sum()
        )
        expected = torch.autograd.grad(loss, a)[0].numpy()
    else:
        jax = pytest.importorskip("jax")
        import jax.numpy as jnp

        x64 = (
            jax.enable_x64
            if hasattr(jax, "enable_x64")
            else jax.experimental.enable_x64
        )
        with x64():

            def ref(t):
                return (
                    jnp.max(t, 1).sum()
                    + jnp.minimum(t, 0.7).sum()
                    + (jnp.clip(t, -1, 1) ** 2).sum()
                )

            expected = jax.grad(ref)(jnp.asarray(data))
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0)


def test_broadcast_clamp_second_order_and_reversed_bounds():
    x = Tensor([[-2.0, 0.0, 2.0], [-3.0, 0.5, 4.0]], dtype="float64")
    lo = Tensor([[-1.0], [-2.0]], dtype=x.dtype)
    hi = Tensor(1.0, dtype=x.dtype)
    df = grad(lambda a, b, c: a.clamp(b, c).square().sum(), (0, 1, 2))

    def project(*args):
        da, db, dc = df(*args)
        return da.sum() + db.sum() + dc

    dx, dl, dh = grad(project, (0, 1, 2))(x, lo, hi)
    np.testing.assert_array_equal(dx.numpy(), [[0, 2, 0], [0, 2, 0]])
    np.testing.assert_array_equal(dl.numpy(), [[2], [2]])
    assert dh.item() == 4
    assert grad(lambda h: x.clamp(3.0, h).sum())(hi).item() == 6
    with pytest.raises(ValueError, match="bound"):
        x.clamp()


@pytest.mark.parametrize("q", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_quantile_signed_zero_consistency(q):
    x = Tensor.from_numpy(
        np.tile(np.array([0.0, -0.0, -0.0, 0.0, -0.0], dtype="float64"), (3, 11))
    )
    y = x.quantile(q)
    recorded = x.require_grad().quantile(q)
    np.testing.assert_array_equal(
        np.signbit(y.numpy()), np.signbit(recorded.detach().numpy())
    )
    position = q * (x.shape[-1] - 1)
    np.testing.assert_array_equal(
        np.signbit(y.numpy()), np.signbit(x.numpy()[:, int(position)])
    )
