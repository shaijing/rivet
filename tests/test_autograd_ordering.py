"""Ordering differentiates values at the ranks selected by the forward pass."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import grad, no_grad, vjp


@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("sorted_", [True, False])
@pytest.mark.parametrize("k", [0, 1, 3, 8, 16, 17, 128])
def test_topk_selection_and_inverse_permutation(largest, sorted_, k):
    raw = np.arange(128 * 3, dtype="float64").reshape(128, 3) % 7
    raw[::13] = np.nan
    x = Tensor.from_numpy(raw).transpose(0, 1).require_grad()
    data = raw.T
    expected = np.argsort(-data if largest else data, axis=1, stable=True)[:, :k]
    if not sorted_:
        expected = np.sort(expected, axis=1)
    y, positions = x.topk_with_indices(k, -1, largest, sorted_)
    seed = Tensor.from_numpy(np.arange(3 * k, dtype="float64").reshape(k, 3)).t()
    np.testing.assert_array_equal(positions.numpy(), expected)
    assert y.requires_grad and not positions.requires_grad
    assert not x.argtopk(k, -1, largest, sorted_).requires_grad
    assert not x.argsort(-1, largest).requires_grad
    with no_grad():
        assert not x.topk(k, -1, largest, sorted_).requires_grad
    y.backward(seed)
    reference = np.zeros_like(data)
    np.put_along_axis(reference, expected, seed.numpy(), axis=1)
    np.testing.assert_array_equal(x.grad.numpy(), reference)
    _, pb = vjp(lambda t: t.topk(k, -1, largest, sorted_), x)
    np.testing.assert_array_equal(pb(seed).numpy(), reference)
    if k == 128 and sorted_:
        for f in (
            lambda t: t.sort(-1, largest),
            lambda t: t.sort_with_indices(-1, largest)[0],
        ):
            np.testing.assert_array_equal(vjp(f, x)[1](seed).numpy(), reference)


@pytest.mark.parametrize("keep", [True, False])
def test_indexed_extrema_and_median_follow_forward_ties_and_first_nan(keep):
    x = Tensor([[0.0, -0.0, 3.0, 3.0], [1.0, np.nan, np.nan, 2.0]], dtype="float64")
    for name, position in [("max", 2), ("min", 0), ("median", 1)]:

        def values(t, name=name, position=position):
            y, i = getattr(t, name + "_with_indices")(-1, keep)
            assert not i.requires_grad
            np.testing.assert_array_equal(i.numpy().reshape(-1), [position, 1])
            return y.sum()

        expected = np.zeros(x.shape)
        expected[0, position] = expected[1, 1] = 1
        np.testing.assert_array_equal(grad(values)(x).numpy(), expected)
        if name == "median":
            np.testing.assert_array_equal(
                grad(lambda t: t.median(-1, keep).sum())(x).numpy(), expected
            )


@pytest.mark.parametrize("keep", [True, False])
@pytest.mark.parametrize("axes", [(2, 0), (0, -1), (0, 1), None, ()])
@pytest.mark.parametrize("q", [0.0, 0.15, 0.5, 1.0])
def test_multi_axis_quantile_gradient_and_hessian_vector(axes, keep, q):
    rng = np.random.default_rng(852)
    data = rng.permutation(24).astype("float64").reshape(4, 3, 2)
    x = Tensor.from_numpy(data).transpose(0, 2)
    direction = Tensor.from_numpy(rng.normal(size=data.shape)).transpose(0, 2)

    def f(t):
        return t.quantile(q, axes, keep)

    y = f(x)
    expected = np.quantile(data.transpose(2, 1, 0), q, axis=axes, keepdims=keep)
    np.testing.assert_allclose(y.numpy(), expected, atol=1e-12)
    np.testing.assert_allclose(
        x.percentile(100 * q, axes, keep).numpy(), expected, atol=1e-12
    )
    df = grad(lambda t: f(t).square().sum())
    hv = grad(lambda t: (df(t) * direction).sum())(x)
    for h in (1e-5, 1e-6):
        plus, minus = x + direction * h, x - direction * h
        difference = (f(plus).square().sum() - f(minus).square().sum()) / (2 * h)
        np.testing.assert_allclose(
            (df(x) * direction).sum().item(), difference.item(), atol=1e-7, rtol=1e-6
        )
        np.testing.assert_allclose(
            hv.numpy(), ((df(plus) - df(minus)) / (2 * h)).numpy(), atol=1e-7, rtol=1e-6
        )


def test_multi_axis_median_positions_and_scalar():
    x = Tensor.from_numpy(np.arange(24, dtype="float64").reshape(2, 3, 4))
    for axes, position in [((2, 0), 6), ((0, 2), 3)]:
        y, ids = x.median_with_indices(axes, True)
        np.testing.assert_array_equal(ids.numpy().reshape(-1), [position] * 3)
        np.testing.assert_array_equal(y.numpy().reshape(-1), [3, 7, 11])
        dx = grad(lambda t, axes=axes: t.median(axes).sum())(x)
        expected = np.zeros(x.shape)
        expected[0, :, 3] = 1
        np.testing.assert_array_equal(dx.numpy(), expected)
    scalar = Tensor(2.0)
    assert grad(lambda t: t.quantile(0.4, None))(scalar).item() == 1.0
    assert grad(lambda t: t.median(None))(scalar).item() == 1.0
    with pytest.raises(ValueError):
        x.quantile(0.5, [1, -2])


def test_quantile_nonfinite_and_equal_positions():
    x = Tensor(
        [
            [np.nan, 1.0, np.nan, 2.0],
            [-np.inf, 0.0, np.inf, np.inf],
            [2.0, 2.0, 2.0, 2.0],
        ],
        dtype="float64",
    )
    df = grad(lambda t: t.quantile(0.5).sum())
    np.testing.assert_array_equal(
        df(x).numpy(), [[1, 0, 0, 0], [0, 0.5, 0.5, 0], [0, 0.5, 0.5, 0]]
    )
    _, pb = vjp(lambda t: t.quantile(0.0), x)
    dx = pb(Tensor([1.0, np.inf, 1.0], dtype="float64"))
    np.testing.assert_array_equal(
        dx.numpy(), [[1, 0, 0, 0], [np.inf, 0, 0, 0], [1, 0, 0, 0]]
    )
    empty = Tensor.zeros((0, 3), dtype="float64")
    assert df(empty).shape == empty.shape
    with pytest.raises(RuntimeError, match="empty"):
        df(empty.t())


@pytest.mark.parametrize("framework", ["torch", "jax"])
def test_ordered_joint_energy_against_frameworks(framework):
    rng = np.random.default_rng(73)
    data, direction = (rng.normal(size=(3, 5)) for _ in range(2))
    x, h = map(Tensor.from_numpy, (data, direction))

    def energy(t):
        return (
            (t.quantile(0.35) + t.median() + t.topk(2).sum(-1) + t.sort()[:, 0])
            .square()
            .sum()
        )

    first = grad(energy)
    actual = first(x), grad(lambda t: (first(t) * h).sum())(x)
    if framework == "torch":
        torch = pytest.importorskip("torch")
        z = torch.tensor(data, requires_grad=True)
        y = (
            z.quantile(0.35, dim=-1)
            + z.median(dim=-1).values
            + z.topk(2).values.sum(-1)
            + z.sort().values[:, 0]
        )
        (g,) = torch.autograd.grad(y.square().sum(), z, create_graph=True)
        (hv,) = torch.autograd.grad(g, z, torch.tensor(direction))
        reference = g.detach().numpy(), hv.numpy()
    else:
        jax = pytest.importorskip("jax")
        import jax.numpy as jnp

        def jax_energy(t):
            y = (
                jnp.quantile(t, 0.35, axis=-1)
                + jnp.median(t, axis=-1)
                + jax.lax.top_k(t, 2)[0].sum(-1)
                + jnp.sort(t)[:, 0]
            )
            return (y**2).sum()

        x64 = (
            jax.enable_x64
            if hasattr(jax, "enable_x64")
            else jax.experimental.enable_x64
        )
        with x64():
            reference = jax.jvp(jax.grad(jax_energy), (data,), (direction,))
    for value, expected in zip(actual, reference, strict=True):
        np.testing.assert_allclose(value.numpy(), expected, atol=1e-10, rtol=1e-10)
