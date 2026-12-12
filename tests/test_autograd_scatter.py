"""Additive, last-write-wins and contiguous slice updates."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import grad, no_grad, vjp


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("index_dtype", ["uint8", "uint32", "int16", "int32", "int64"])
def test_duplicate_winners_follow_logical_order(dtype, index_dtype):
    x = Tensor.ones((2, 3), dtype=dtype).require_grad()
    s = Tensor([[5, 6], [7, 8], [9, 10]], dtype=dtype).t().require_grad()
    ids = Tensor([[2, 1], [0, 1], [2, 0]], dtype=index_dtype).t()
    g = Tensor([[1, 4], [2, 5], [3, 6]], dtype=dtype).t()
    assert not g.is_contiguous() and not s.is_contiguous() and not ids.is_contiguous()
    x.scatter(ids, s, -1).backward(g)
    np.testing.assert_array_equal(x.grad.numpy(), [[0, 2, 0], [0, 0, 6]])
    np.testing.assert_array_equal(s.grad.numpy(), [[0, 1, 3], [0, 5, 4]])
    old = x.grad
    x.zero_grad()
    s.zero_grad()
    x.scatter_add(ids, s, -1).backward(g)
    np.testing.assert_array_equal(x.grad.numpy(), g.numpy())
    np.testing.assert_array_equal(s.grad.numpy(), [[3, 1, 3], [5, 5, 4]])
    np.testing.assert_array_equal(old.numpy(), [[0, 2, 0], [0, 0, 6]])
    assert ids.grad is None
    with no_grad():
        assert not x.scatter(ids, s, 1).requires_grad
    _, apply = vjp(lambda a: a.scatter(ids, a, 1), x)
    np.testing.assert_array_equal(apply(g).numpy(), [[0, 3, 3], [0, 5, 10]])


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_last_writer_is_per_lane_and_independent_of_seed_layout(axis):
    rng = np.random.default_rng(19)
    dst = (3, 4, 5)
    src = list(dst)
    src[axis] += 5
    index = rng.integers(dst[axis], size=src)
    ids = Tensor.from_numpy(index)
    a = Tensor.zeros(dst, dtype="float64")
    b = Tensor.ones(src, dtype=a.dtype)
    g = Tensor.from_numpy(rng.normal(size=dst[::-1])).transpose(0, 2)
    ga = g.numpy().copy()
    gb = np.zeros(src)
    last = {}
    for coord in np.ndindex(*src):
        target = list(coord)
        target[axis] = index[coord]
        last[tuple(target)] = coord
    for target, coord in last.items():
        gb[coord] = ga[target]
        ga[target] = 0

    def energy(x, y):
        return (x.scatter(ids, y, axis) * g).sum()

    dy, dx = grad(energy, (1, 0))(a, b)
    np.testing.assert_array_equal(dx.numpy(), ga)
    np.testing.assert_array_equal(dy.numpy(), gb)


@pytest.mark.parametrize("op", ["scatter", "scatter_add", "index_add"])
def test_concurrent_empty_updates_and_failed_validation(op):
    x = Tensor.ones((2, 3), dtype="float64").require_grad()
    src = Tensor.zeros((2, 0), dtype=x.dtype).require_grad()
    ids = Tensor.zeros((0,) if op == "index_add" else (2, 0), dtype="int64")
    getattr(x, op)(ids, src, 1).sum().backward()
    np.testing.assert_array_equal(x.grad.numpy(), np.ones(x.shape))
    assert src.grad.shape == src.shape

    def apply(s):
        indexes = Tensor([1, 1, 0], dtype="int64")
        if op != "index_add":
            indexes = indexes.broadcast_to(x.shape)
        return getattr(x, op)(indexes, s, 1)

    _, pb = vjp(apply, x)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for result in pool.map(pb, [x] * 8):
            row = [0, 1, 1] if op == "scatter" else [1, 1, 1]
            np.testing.assert_array_equal(result.numpy(), [row, row])

    for bad in (-1, 3):
        indexes = Tensor([bad, 0, 1], dtype="int64")
        if op != "index_add":
            indexes = indexes.broadcast_to(x.shape)
        with pytest.raises(IndexError):
            getattr(x, op)(indexes, x, 1)
    np.testing.assert_array_equal(x.grad.numpy(), np.ones(x.shape))


@pytest.mark.parametrize("op", ["scatter", "scatter_add", "index_add", "slice_scatter"])
def test_first_second_and_mixed_seed_differences(op):
    rng = np.random.default_rng(659)
    x = Tensor.from_numpy(rng.normal(size=(3, 4))).t()
    s = Tensor.from_numpy(rng.normal(size=(3, 2))).t()
    v = Tensor.from_numpy(rng.normal(size=(3, 2))).t()
    ids = Tensor([2, 2], dtype="int64")
    if op != "index_add":
        ids = ids.unsqueeze(-1).broadcast_to(s.shape)

    def f(t):
        if op == "slice_scatter":
            return x.slice_scatter(t, 0, 1)
        return getattr(x, op)(ids, t, 0)

    def loss(t):
        return f(t).square().sum()

    df = grad(loss)
    hv = grad(lambda t: (df(t) * v).sum())(s)
    _, pb = vjp(f, s)
    # Create the pullback inside the outer transformation.
    jv = grad(lambda g: (vjp(f, s)[1](g) * v).sum())(x)
    for h in (1e-5, 1e-6):
        sp, sm = s + v * h, s - v * h
        numeric = (loss(sp) - loss(sm)) / (2 * h)
        np.testing.assert_allclose(
            (df(s) * v).sum().item(), numeric.item(), rtol=1e-8, atol=1e-9
        )
        np.testing.assert_allclose(
            hv.numpy(), ((df(sp) - df(sm)) / (2 * h)).numpy(), rtol=1e-8, atol=1e-9
        )
        np.testing.assert_allclose(
            jv.numpy(), ((f(sp) - f(sm)) / (2 * h)).numpy(), rtol=1e-8, atol=1e-9
        )
    np.testing.assert_allclose(
        (pb(x) * v).sum().item(), (jv * x).sum().item(), rtol=1e-14, atol=1e-14
    )


def test_slice_updates_broadcast_source_and_overlap():
    x = Tensor.ones((3, 3), dtype="float64")
    g = Tensor.from_numpy(np.arange(1.0, 10.0).reshape(3, 3))
    scalar = Tensor(2.0, dtype=x.dtype)
    dx, ds = grad(lambda a, s: (a.slice_scatter0(s, 1) * g).sum(), (0, 1))(x, scalar)
    assert ds.item() == 15.0
    np.testing.assert_array_equal(dx.numpy(), [[1, 2, 3], [0, 0, 0], [7, 8, 9]])
    s = Tensor([1.0, 3.0], dtype=x.dtype)
    ds = grad(lambda t: (x.slice_scatter(t, -1, 1) * g).sum())(s)
    np.testing.assert_array_equal(ds.numpy(), [15, 18])
    _, pb = vjp(lambda t: t.slice_scatter(t[:, :2], 1, 1), x)
    np.testing.assert_array_equal(pb(g).numpy(), [[3, 3, 0], [9, 6, 0], [15, 9, 0]])


def test_nonfinite_overwrite_is_selection():
    x = Tensor.ones((3,)).require_grad()
    s = Tensor.ones((3,)).require_grad()
    idx = Tensor([1, 1, 2], dtype="int64")
    x.scatter(idx, s, 0).backward(Tensor([np.inf, np.nan, -np.inf], dtype=x.dtype))
    np.testing.assert_array_equal(x.grad.numpy(), [np.inf, 0, 0])
    np.testing.assert_array_equal(s.grad.numpy(), [0, np.nan, -np.inf])


def reference(op):
    ids = Tensor([2, 1, 2], dtype="int64")
    x = Tensor([1.0, 2.0, 3.0], dtype="float64")
    s = Tensor([5.0, 3.0, 4.0], dtype=x.dtype)
    g = Tensor([7.0, 11.0, 13.0], dtype=x.dtype)
    return grad(lambda a, b: getattr(a, op)(ids, b, 0).dot(g), (0, 1))(x, s)


@pytest.mark.parametrize("op", ["scatter", "scatter_add", "index_add"])
def test_torch_reference(op):
    torch = pytest.importorskip("torch")
    x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, requires_grad=True)
    s = torch.tensor([5.0, 3.0, 4.0], dtype=torch.float64, requires_grad=True)
    g = torch.tensor([7.0, 11.0, 13.0], dtype=torch.float64)
    ids = torch.tensor([2, 1, 2])
    if op == "scatter":
        # A single torch.scatter with repeated writes gives all sources
        # cotangents. Sequence singleton writes to define the same function.
        y = x
        for i in range(3):
            y = y.scatter(0, ids[i : i + 1], s[i : i + 1])
    else:
        y = getattr(x, op)(0, ids, s)
    expected = torch.autograd.grad(y, (x, s), g)
    for actual, target in zip(reference(op), expected, strict=True):
        np.testing.assert_array_equal(actual.numpy(), target.numpy())


@pytest.mark.parametrize("op", ["scatter", "scatter_add", "index_add"])
def test_jax_reference(op):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    def update(x, s):
        ids = jnp.array([2, 1, 2])
        if op == "scatter":
            for i in range(3):
                x = x.at[ids[i]].set(s[i])
            return x
        return x.at[ids].add(s)

    x64 = jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
    with x64():
        _, pull = jax.vjp(
            update, jnp.array([1.0, 2.0, 3.0]), jnp.array([5.0, 3.0, 4.0])
        )
        expected = pull(jnp.array([7.0, 11.0, 13.0]))
        for actual, target in zip(reference(op), expected, strict=True):
            np.testing.assert_array_equal(actual.numpy(), target)
