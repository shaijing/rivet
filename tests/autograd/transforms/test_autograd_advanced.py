"""Logical coordinates, repeated advanced keys, and functional overwrite VJPs."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import grad, vjp


def values(a):
    return Tensor.from_numpy(np.asarray(a, dtype=np.float64))


def test_repeated_list_and_tensor_keys():
    x = values([1, 2, 3]).require_grad()
    x[[0, 0, 2]].sum().backward()
    np.testing.assert_array_equal(x.grad.numpy(), [2, 0, 1])
    for key in (Tensor([0, 0, -1]), [[0, 0], [-1, 0]], [], [True, False, True]):
        npkey = key.numpy() if isinstance(key, Tensor) else key
        expected = np.zeros(3)
        np.add.at(expected, npkey, 1)
        actual = grad(lambda t, key=key: t[key].sum())(x)
        np.testing.assert_array_equal(actual.numpy(), expected)
    np.testing.assert_array_equal(x.grad.numpy(), [2, 0, 1])


def test_mixed_mask_and_integer_broadcast():
    data = np.arange(120.0).reshape(2, 3, 4, 5)
    x = values(data.swapaxes(2, 3)).t()
    m = np.array([True, False, True])
    m2 = np.array([[False, True, False], [True, False, False]])
    for keys in [
        (slice(None), m, [1, 2], slice(None, None, -1)),
        (m2, Ellipsis, [0, 2]),
        (None, m2, slice(None, None, -1), [3, 0]),
        (Ellipsis, np.array([True, False, True, False]), slice(None)),
        (np.array([[-1], [0]]), slice(None, None, -1), np.array([0, 2, 1]), 1),
        ([0, 0, 1], None, slice(None), [1, 1, 0], slice(None)),
        (np.array([True, False]), slice(None), slice(None), 1),
        (np.array([False, False]), Ellipsis),
        (slice(None), np.array(True), 1, Ellipsis),
    ]:
        key = tuple(
            Tensor.from_numpy(i) if isinstance(i, np.ndarray) else i for i in keys
        )
        f = lambda t, key=key: t[key]
        result, pb = vjp(f, x)
        np.testing.assert_array_equal(result.numpy(), data[keys])
        seeds = np.arange(data[keys].size, dtype=np.float64).reshape(data[keys].shape)
        seed = values(seeds.swapaxes(-2, -1)).t() if seeds.ndim >= 2 else values(seeds)
        expected = np.zeros_like(data)
        np.add.at(expected, keys, seeds)
        np.testing.assert_array_equal(pb(seed).numpy(), expected)
        mixed = grad(lambda g, f=f: (vjp(f, x)[1](g) * x).sum())(seed)
        np.testing.assert_array_equal(mixed.numpy(), data[keys])


@pytest.mark.parametrize("add", [False, True])
def test_nd_prefix_duplicate_writes_and_broadcast(add):
    base = values(np.arange(12.0).reshape(2, 3, 2)).t().require_grad()
    src = values([[1.0], [2.0], [3.0]]).require_grad()
    ids = Tensor([[0, 1, 0], [1, 0, 1]]).t()
    seed = values(np.arange(12.0).reshape(2, 3, 2) + 1).t()
    base.scatter_nd(ids, src, add=add).backward(seed)
    expected = seed.numpy().copy()
    sources = expected[[0, 1, 0], [1, 0, 1]].sum(axis=1, keepdims=True)
    if not add:
        expected[[0, 1], [1, 0]] = 0
        sources[0] = 0
    np.testing.assert_array_equal(base.grad.numpy(), expected)
    np.testing.assert_array_equal(src.grad.numpy(), sources)
    assert not ids.requires_grad
    gathered = grad(lambda t: t.gather_nd(ids).sum())(base)
    expected = np.zeros(base.shape)
    expected[0, 1] = 2
    expected[1, 0] = 1
    np.testing.assert_array_equal(gathered.numpy(), expected)


def test_nd_zero_depth_and_empty_coordinates():
    x = values([[1, 2], [3, 4]])
    coords = Tensor.zeros((2, 0), dtype="int64")
    np.testing.assert_array_equal(
        grad(lambda t: t.gather_nd(coords).sum())(x).numpy(), np.full(x.shape, 2)
    )
    for add in (False, True):
        fn = lambda t, s, add=add: t.scatter_nd(coords, s, add=add).sum()
        dx, ds = grad(fn, (0, 1))(x, values([[[1]], [[2]]]))
        np.testing.assert_array_equal(dx.numpy(), np.full(x.shape, int(add)))
        np.testing.assert_array_equal(ds.numpy().reshape(-1), [4 * int(add), 4])
    empty = Tensor.zeros((0, 2), dtype="int64")
    s = values(3.0).require_grad()
    x.scatter_nd(empty, s).sum().backward()
    assert s.grad.item() == 0


def test_select_assign_last_duplicate_and_aliases():
    x = values([[1, 2, 3], [4, 5, 6]])
    idx = Tensor([1, 0, 1])
    seed = values([[2, 3], [4, 5], [6, 7]]).t()
    f = lambda t, s: (t.select_assign(idx, s, 1) * seed).sum()
    dx, ds = grad(f, (0, 1))(x, x)
    np.testing.assert_array_equal(dx.numpy(), [[0, 0, 6], [0, 0, 7]])
    np.testing.assert_array_equal(ds.numpy(), [[0, 2, 4], [0, 3, 5]])
    np.testing.assert_array_equal(grad(lambda t: f(t, t))(x).numpy(), (dx + ds).numpy())
    with pytest.raises(IndexError):
        x.require_grad().select_assign(Tensor([3]), values(1.0), 1)


def test_slice_assign_reverse_broadcast_and_fill():
    x = values(np.arange(20.0).reshape(4, 5))
    seed = values(np.arange(20.0).reshape(5, 4)).t()
    key = (slice(None, None, -2), slice(4, None, -2))
    dx, ds = grad(lambda a, b: (a.slice_assign(key, b) * seed).sum(), (0, 1))(
        x, values([[1, 2, 3]])
    )
    expected = seed.numpy().copy()
    np.testing.assert_array_equal(ds.numpy(), expected[key].sum(0, keepdims=True))
    expected[key] = 0
    np.testing.assert_array_equal(dx.numpy(), expected)
    np.testing.assert_array_equal(
        vjp(lambda t: t.slice_fill(key, 0.0), x)[1](seed).numpy(), expected
    )
    s = values(1.0).require_grad()
    x.slice_assign(slice(0, 0), s).sum().backward()
    assert s.grad.item() == 0
    # A zero-stride leaf still has one independent gradient per logical cell.
    repeated = values(5.0).broadcast_to((2, 3)).require_grad()
    x.slice_assign(key, repeated).backward(seed)
    np.testing.assert_array_equal(repeated.grad.numpy(), seed.numpy()[key])


@pytest.mark.parametrize("add", [False, True])
def test_duplicate_update_mixed_vjp_and_finite_difference(add):
    x = values([[1.2, -0.8], [0.7, 0.9], [1.2, 1.4]])
    u = values([[-1.0], [0.25], [0.75]])
    h = values([[0.4], [-0.1], [1.2]])
    ids = Tensor([[1], [2], [1]])

    def loss(t, s):
        y = t.scatter_nd(ids, s, add=add)
        return y.gather_nd(ids).square().sum() + y[[0, 2, 0], :].square().sum()

    first = grad(loss, (0, 1))

    def projection(t, s):
        return (first(t, s)[1] * h).sum()

    hessian = grad(projection, (0, 1))(x, u)
    for step in (1e-5, 1e-6):
        a, b = u + h * step, u - h * step
        d = (loss(x, a) - loss(x, b)).item() / (2 * step)
        np.testing.assert_allclose(projection(x, u).item(), d, rtol=1e-8, atol=1e-9)
        for actual, plus, minus in zip(hessian, first(x, a), first(x, b), strict=True):
            np.testing.assert_allclose(
                actual.numpy(),
                (plus - minus).numpy() / (2 * step),
                rtol=1e-8,
                atol=1e-9,
            )


@pytest.mark.parametrize("framework", ["torch", "jax"])
def test_additive_index_reference(framework):
    data = np.arange(12.0, dtype=np.float64).reshape(3, 4) / 10
    direction = data + 0.25
    ids = np.array([[0, 2], [0, 2], [2, 0], [1, 3]])
    a, b = ids.T
    coordinates = Tensor.from_numpy(ids)

    def energy(t):
        y = t.scatter_nd(coordinates, t.gather_nd(coordinates), add=True)
        return y[[1, 0, 0], :].square().sum() + y.square().sum()

    x, v = values(data), values(direction)
    first = grad(energy)
    second = grad(lambda t: (first(t) * v).sum())
    if framework == "torch":
        torch = pytest.importorskip("torch")
        z = torch.tensor(data, requires_grad=True)
        y = z.index_put((torch.tensor(a), torch.tensor(b)), z[a, b], accumulate=True)
        e = y[[1, 0, 0], :].square().sum() + y.square().sum()
        dx = torch.autograd.grad(e, z, create_graph=True)[0]
        hv = torch.autograd.grad((dx * torch.tensor(direction)).sum(), z)[0]
        refs = dx.detach().numpy(), hv.numpy()
    else:
        jax = pytest.importorskip("jax")
        import jax.numpy as jnp

        x64 = (
            jax.enable_x64
            if hasattr(jax, "enable_x64")
            else jax.experimental.enable_x64
        )
        with x64():

            def objective(t):
                y = t.at[a, b].add(t[a, b])
                return (y[jnp.array([1, 0, 0]), :] ** 2).sum() + (y**2).sum()

            z = jnp.asarray(data)
            df = jax.grad(objective)
            refs = df(z), jax.grad(lambda t: (df(t) * direction).sum())(z)
    for value, ref in zip((first(x), second(x)), refs, strict=True):
        np.testing.assert_allclose(value.numpy(), ref, rtol=1e-14, atol=1e-15)


def test_mask_precedence_and_nonfinite_overwrite():
    x = values([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    prefix = Tensor([1, 0], dtype="uint8")
    np.testing.assert_array_equal(x[prefix].numpy(), [[1, 2, 3]])
    trailing = Tensor([0, 1, 1], dtype="uint8")
    np.testing.assert_array_equal(x[trailing].numpy(), [2, 3, 5, 6])
    with pytest.raises(ValueError, match="boolean mask"):
        _ = x[trailing, ...]
    s = values([[1.0], [2.0]]).require_grad()
    seed = values([[float("nan"), 0.0, 0.0], [3.0, 4.0, 5.0]])
    t = x.require_grad()
    t.scatter_nd(Tensor([[0], [0]]), s).backward(seed)
    np.testing.assert_array_equal(t.grad.numpy(), [[0.0, 0.0, 0.0], [3.0, 4.0, 5.0]])
    np.testing.assert_array_equal(s.grad.numpy(), [[0.0], [np.nan]])
