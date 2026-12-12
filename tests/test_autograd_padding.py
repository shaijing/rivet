"""Padding VJPs crop constant regions and add every mapped border contribution."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import grad, no_grad, vjp

MODES = ("constant", "edge", "reflect", "circular")
WIDTHS = [(1, 2), (2, 1)]


def strided(data):
    return Tensor.from_numpy(data.T.copy()).permute(tuple(reversed(range(data.ndim))))


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_padding_values_first_and_second_order(mode, dtype):
    rng = np.random.default_rng(53)
    data = rng.normal(size=(2, 3, 4)).astype(dtype)
    x = strided(data).require_grad()
    options = {"value": -5.0} if mode == "constant" else {}

    def f(t):
        return t.pad(WIDTHS, mode, **options)

    def energy(t):
        return f(t).square().sum()

    output, pb = vjp(f, x)
    with no_grad():
        assert not f(x).requires_grad
        assert not x.pad([(0, 0)], mode).requires_grad
    # Derive the logical coordinate map independently of backward.
    ids = np.arange(data.size).reshape(data.shape)
    np_mode = "wrap" if mode == "circular" else mode
    args = {"constant_values": -1} if mode == "constant" else {}
    positions = np.pad(ids, [(0, 0), *WIDTHS], np_mode, **args)
    values = np.append(data.ravel(), -5.0)
    np.testing.assert_array_equal(output.numpy(), values[positions])
    valid = positions >= 0
    seed = rng.normal(size=output.shape).astype(dtype)
    seed[~valid] = np.nan
    expected = np.zeros(data.size, dtype=dtype)
    np.add.at(expected, positions[valid], seed[valid])
    dx = pb(strided(seed))
    tol = 2e-5 if dtype == "float32" else 1e-10
    np.testing.assert_allclose(
        dx.numpy(), expected.reshape(data.shape), atol=tol, rtol=tol
    )
    assert x.grad is None
    f(x).backward(strided(seed))
    np.testing.assert_array_equal(x.grad.numpy(), dx.numpy())
    h = strided(rng.normal(size=data.shape).astype(dtype))
    df = grad(energy)
    hv = grad(lambda t: (df(t) * h).sum())(x)
    counts = np.bincount(positions[valid], minlength=data.size).reshape(data.shape)
    np.testing.assert_allclose(hv.numpy(), 2 * h.numpy() * counts, atol=tol, rtol=tol)
    if dtype == "float64":
        for step in (1e-5, 1e-6):
            plus, minus = x.detach() + step * h, x.detach() - step * h
            first = (energy(plus) - energy(minus)).item() / (2 * step)
            np.testing.assert_allclose(
                (df(x) * h).sum().item(), first, atol=1e-7, rtol=1e-6
            )
            np.testing.assert_allclose(
                hv.numpy(),
                ((df(plus) - df(minus)) / (2 * step)).numpy(),
                atol=1e-7,
                rtol=1e-6,
            )


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("framework", ["jax", "torch"])
def test_padding_against_frameworks(mode, framework):
    rng = np.random.default_rng(449)
    data, direction = (rng.normal(size=(2, 3, 4)) for _ in range(2))
    x, h = map(strided, (data, direction))
    df = grad(lambda t: t.pad(WIDTHS, mode).square().sum())
    actual = df(x), grad(lambda t: (df(t) * h).sum())(x)
    if framework == "torch":
        torch = pytest.importorskip("torch")
        t = torch.tensor(data, requires_grad=True)
        padded = torch.nn.functional.pad(
            t, (2, 1, 1, 2), "replicate" if mode == "edge" else mode
        )
        (g,) = torch.autograd.grad(padded.square().sum(), t, create_graph=True)
        (hv,) = torch.autograd.grad(g, t, torch.tensor(direction))
        expected = g.detach().numpy(), hv.numpy()
    else:
        jax = pytest.importorskip("jax")
        import jax.numpy as jnp

        def energy(t):
            padded = jnp.pad(
                t, [(0, 0), *WIDTHS], "wrap" if mode == "circular" else mode
            )
            return (padded**2).sum()

        x64 = (
            jax.enable_x64
            if hasattr(jax, "enable_x64")
            else jax.experimental.enable_x64
        )
        with x64():
            expected = jax.jvp(jax.grad(energy), (data,), (direction,))
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_allclose(a.numpy(), b, atol=1e-10, rtol=1e-10)


def test_circular_multiple_periods_broadcast_and_validation():
    x = Tensor([1.0, 2.0, 3.0], dtype="float64")
    y = x.pad([(8, 7)], "circular")
    positions = np.arange(-8, 10) % 3
    np.testing.assert_array_equal(y.numpy(), x.numpy()[positions])
    dx = grad(lambda t: t.broadcast_to((2, 3)).pad([(4, 3), (8, 7)], "circular").sum())(
        x
    )
    np.testing.assert_array_equal(dx.numpy(), [54.0, 54.0, 54.0])
    with pytest.raises(ValueError, match="circular"):
        x[:0].pad([(0, 1)], "circular")
    with pytest.raises(ValueError, match="value"):
        x.pad([(1, 1)], "circular", value=0)
    with pytest.raises(ValueError, match="reflect"):
        x.pad([(0, 3)], "reflect")
    np.testing.assert_array_equal(
        grad(lambda t: t.pad_with_same(-1, 2, 3).sum())(x).numpy(), [3.0, 1.0, 4.0]
    )
    np.testing.assert_array_equal(
        grad(lambda t: t.pad_with_zeros(-1, 2, 3).sum())(x).numpy(), [1.0, 1.0, 1.0]
    )
    assert grad(lambda t: t.pad_constant([(4, 5)], np.nan).sum())(x[:0]).shape == (0,)


@pytest.mark.parametrize("side", ["left", "right"])
def test_pad_sequence_repeated_samples_and_empty_sequences(side):
    a = strided(np.arange(6, dtype="float64").reshape(3, 2))
    b = strided(np.array([[7.0, 8.0]]))

    def f(x, y):
        result, lengths = Tensor.pad_sequence(
            [y, x, x[:0], y], np.nan, padding_side=side, return_lengths=True
        )
        assert not lengths.requires_grad and not lengths.lengths_to_mask().requires_grad
        np.testing.assert_array_equal(lengths.numpy(), [1, 3, 0, 1])
        return result

    seed = strided(np.arange(24, dtype="float64").reshape(4, 3, 2))
    dy, dx = grad(lambda x, y: (f(x, y) * seed).sum(), (1, 0))(a, b)
    np.testing.assert_array_equal(dx.numpy(), seed.numpy()[1])
    start = 2 if side == "left" else 0
    np.testing.assert_array_equal(
        dy.numpy(), seed.numpy()[[0, 3], start].sum(0, keepdims=True)
    )

    def projection(y):
        return grad(lambda t: f(a, t).square().sum())(y).sum()

    np.testing.assert_array_equal(grad(projection)(b).numpy(), [[4.0, 4.0]])
    empty = grad(lambda t: Tensor.pad_sequence([t, t], padding_side=side).sum())(a[:0])
    assert empty.shape == (0, 2)


def test_stack_padded_reuses_pullback_and_crops_every_axis():
    x = strided(np.arange(6, dtype="float64").reshape(2, 3))

    def f(t):
        return Tensor.stack_padded([t, t.t(), t[:, :1], t[:0]], (4, 5), np.nan)

    y, pb = vjp(f, x)
    data = np.arange(80, dtype="float64").reshape(y.shape)
    expected = data[0, :2, :3] + data[1, :3, :2].T
    expected[:, :1] += data[2, :2, :1]
    scales = [-1.0, 0.0, 2.0, 3.0]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for scale, gradient in zip(
            scales, pool.map(pb, [strided(s * data) for s in scales]), strict=True
        ):
            np.testing.assert_array_equal(gradient.numpy(), expected * scale)
    scalar = Tensor(2.0)
    assert grad(lambda t: Tensor.stack_padded([t, t], (), 0).sum())(scalar).item() == 2


@pytest.mark.parametrize("framework", ["torch", "jax"])
def test_padded_batches_against_frameworks(framework):
    rng = np.random.default_rng(648)
    data, direction = (rng.normal(size=(3, 2)) for _ in range(2))
    x, h = map(strided, (data, direction))
    weights = rng.normal(size=(3, 3, 2))
    scale = strided(weights)

    def energy(t):
        seq = Tensor.pad_sequence([t[:1], t, t[:1]], padding_side="left")
        batch = Tensor.stack_padded([t, t[:, :1]], (3, 2), 0)
        return (seq * scale).square().sum() + batch.square().sum()

    df = grad(energy)
    hv = grad(lambda t: (df(t) * h).sum())(x)
    for step in (1e-5, 1e-6):
        plus, minus = x + step * h, x - step * h
        first = (energy(plus) - energy(minus)).item() / (2 * step)
        np.testing.assert_allclose(
            (df(x) * h).sum().item(), first, rtol=1e-6, atol=1e-7
        )
        np.testing.assert_allclose(
            hv.numpy(),
            ((df(plus) - df(minus)) / (2 * step)).numpy(),
            rtol=1e-6,
            atol=1e-7,
        )
    if framework == "torch":
        torch = pytest.importorskip("torch")
        t = torch.tensor(data, requires_grad=True)
        seq = torch.nn.utils.rnn.pad_sequence(
            [t[:1], t, t[:1]], batch_first=True, padding_side="left"
        )
        batch = torch.stack([t, torch.nn.functional.pad(t[:, :1], (0, 1))])
        loss = (seq * torch.tensor(weights)).square().sum() + batch.square().sum()
        (g,) = torch.autograd.grad(loss, t, create_graph=True)
        (hv_ref,) = torch.autograd.grad(g, t, torch.tensor(direction))
        expected = g.detach().numpy(), hv_ref.numpy()
    else:
        jax = pytest.importorskip("jax")
        import jax.numpy as jnp

        def jax_energy(t):
            short = jnp.pad(t[:1], ((2, 0), (0, 0)))
            seq = jnp.stack([short, t, short])
            batch = jnp.stack([t, jnp.pad(t[:, :1], ((0, 0), (0, 1)))])
            return ((seq * weights) ** 2).sum() + (batch**2).sum()

        x64 = (
            jax.enable_x64
            if hasattr(jax, "enable_x64")
            else jax.experimental.enable_x64
        )
        with x64():
            expected = jax.jvp(jax.grad(jax_energy), (data,), (direction,))
    for actual, ref in zip((df(x), hv), expected, strict=True):
        np.testing.assert_allclose(actual.numpy(), ref, atol=1e-10, rtol=1e-10)
