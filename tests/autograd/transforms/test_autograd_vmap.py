"""Logical batch axes compose with Rust gradients and deterministic random streams."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from rivet import Generator, Tensor
from rivet.autograd import grad, no_grad, vjp, vmap


def data():
    x = np.arange(1.0, 13.0).reshape(3, 4) * 0.25
    w = np.array([-0.5, 2.0, 1.5, -1.0])
    return Tensor.from_numpy(x.T.copy()).t(), Tensor.from_numpy(w)


def energy(x, w):
    return (x * w).square().sum()


def test_per_example_gradient_vs_reduced_batch():
    x, w = data()
    dw = grad(energy, 1)
    each = vmap(dw, in_axes=(0, None))(x, w)
    loop = Tensor.stack([dw(x[i], w) for i in range(x.shape[0])])
    np.testing.assert_array_equal(each.numpy(), loop.numpy())
    batch_sum = grad(lambda b: energy(x, b))(w)
    np.testing.assert_array_equal(batch_sum.numpy(), each.sum(0).numpy())
    assert each.shape == (3, 4) and batch_sum.shape == w.shape
    result = vmap(grad(energy, (0, 1)), (0, None), (-1, 0))(x, w)
    np.testing.assert_array_equal(result[1].numpy(), each.numpy())
    np.testing.assert_array_equal(result[0].numpy(), (2 * x.numpy() * w.numpy() ** 2).T)
    with no_grad():
        out = vmap(Tensor.square)(x.require_grad())
    assert not out.requires_grad


def test_mapped_gradient_outer_direction_and_vjp_seed():
    x, w = data()
    u = Tensor.from_numpy(np.arange(1.0, 13.0).reshape(4, 3)).t()
    each = vmap(grad(energy, 0), in_axes=(-2, None))
    mixed = grad(lambda b: (each(x, b) * u).sum())(w)
    expected = (4 * x.numpy() * w.numpy() * u.numpy()).sum(0)
    np.testing.assert_array_equal(mixed.numpy(), expected)
    for h in (1e-5, 1e-6):
        projected = ((each(x, w + h) - each(x, w - h)) * u).sum().item() / (2 * h)
        np.testing.assert_allclose(mixed.sum().item(), projected, rtol=1e-8)
    _, pb = vjp(vmap(Tensor.sin), x)
    np.testing.assert_allclose(pb(u).numpy(), u.numpy() * np.cos(x.numpy()), rtol=1e-14)


def test_nested_axes_trees_static_config_and_kwargs():
    x, w = data()
    nested = vmap(vmap(Tensor.square), in_axes=1, out_axes=-1)
    np.testing.assert_array_equal(nested(x).numpy(), x.numpy() ** 2)
    config = {"x": x, "params": [w, 2.0]}

    def f(item, *, shift):
        weights, scale = item["params"]
        y = item["x"] * weights * scale + shift
        return OrderedDict([("score", y.sum()), ("outputs", [y, (y.square(),)])])

    mapped = vmap(f, in_axes=({"params": [None, None], "x": 0},), out_axes=(0, 1, -1))
    out = mapped(config, shift=1.0)
    assert isinstance(out, OrderedDict) and list(out) == ["score", "outputs"]
    expected = x.numpy() * w.numpy() * 2 + 1
    np.testing.assert_array_equal(out["score"].numpy(), expected.sum(1))
    np.testing.assert_array_equal(out["outputs"][0].numpy(), expected.T)
    np.testing.assert_array_equal(out["outputs"][1][0].numpy(), (expected**2).T)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_empty_axes_use_one_shape_prototype_and_keep_derivatives(dtype):
    x = Tensor.zeros((2, 0, 3), dtype=dtype).require_grad()
    rng = Generator(48)
    calls = []

    def f(t):
        calls.append(t.shape)
        return t.sum(-1), t + t.rand_like(generator=rng)

    y, z = vmap(f, 1, (0, -1), randomness="split")(x)
    assert calls == [(2, 3)] and rng.state == 48
    assert y.shape == (0, 2) and z.shape == (2, 3, 0)
    (y.sum() + z.sum()).backward()
    assert x.grad.shape == x.shape


@pytest.mark.parametrize("mode", ["same", "different", "split"])
def test_random_generators_replay_and_split(mode):
    x, _ = data()
    g = Generator(751)
    ref = Generator(751)
    result = vmap(lambda t: t.randn_like(generator=g), randomness=mode)(x)
    if mode == "same":
        expected = Tensor.randn((4,), dtype=x.dtype, generator=ref).broadcast_to(
            x.shape
        )
    else:
        expected = Tensor.stack(
            [Tensor.randn((4,), dtype=x.dtype, generator=ref.fork(i)) for i in range(3)]
        )
        ref.next_u64()
    np.testing.assert_array_equal(result.numpy(), expected.numpy())
    assert g.state == ref.state
    seeded = vmap(lambda t: t.rand_like(seed=3), randomness=mode)(x)
    assert np.array_equal(seeded.numpy()[0], seeded.numpy()[1]) == (mode == "same")


@pytest.mark.parametrize("mode", ["same", "different"])
def test_several_random_sites_and_nested_maps(mode):
    x, _ = data()
    rng = Generator(47)

    def draws(t):
        return (
            Tensor.randint(0, 100, (4,), generator=rng),
            Tensor.randperm(8, generator=rng),
            t.multinomial(4, replacement=True, generator=rng),
            Tensor(rng.next_f64(), dtype=t.dtype),
        )

    result = vmap(draws, randomness=mode)(Tensor.ones(x.shape, dtype=x.dtype))
    if mode == "same":
        for part in result:
            np.testing.assert_array_equal(part.numpy()[0], part.numpy()[1])
    else:
        assert result[3].numpy()[0] != result[3].numpy()[1]
    nested = vmap(
        vmap(lambda t: t.rand_like(seed=7), randomness="different"), randomness="same"
    )
    y = nested(x).numpy()
    np.testing.assert_array_equal(y[0], y[1])
    assert y[0, 0] != y[0, 1]


def test_randomness_error_scope_and_thread_isolation():
    x, _ = data()
    rng = Generator(891)
    for op in (
        lambda t: t.rand_like(generator=rng),
        lambda t: t.randn_like(seed=12),
        lambda t: Tensor.randperm(3, generator=rng),
        lambda t: Tensor(rng.next_f64(), dtype=t.dtype),
    ):
        with pytest.raises(ValueError, match="random"):
            vmap(op)(x)
        assert rng.state == 891

    def draw(mode):
        return vmap(lambda t: t.rand_like(seed=99), randomness=mode)(x).numpy()

    with ThreadPoolExecutor(max_workers=4) as pool:
        for mode, result in zip(
            ["same", "different"] * 8,
            pool.map(draw, ["same", "different"] * 8),
            strict=True,
        ):
            assert np.array_equal(result[0], result[1]) == (mode == "same")
    assert rng.next_u64() == Generator(891).next_u64()


def test_validation_and_exception_recovery():
    x, w = data()
    for invalid in [
        lambda: vmap(Tensor.square, 2)(x),
        lambda: vmap(Tensor.square, None)(x),
        lambda: vmap(Tensor.square, out_axes=-3)(x),
        lambda: vmap(energy, (0,))(x, w),
        lambda: vmap(energy, (0, 0))(x, w),
        lambda: vmap(Tensor.square, randomness="maybe"),
        lambda: vmap(Tensor.square, out_axes=[0, 1])(x),
    ]:
        with pytest.raises(ValueError):
            invalid()
    with pytest.raises(TypeError):
        vmap(Tensor.square, True)
    with pytest.raises(TypeError):
        vmap(lambda a, b: a * b)(x, 2)

    def bad(t):
        raise LookupError("marked callback")

    with pytest.raises(LookupError, match="marked callback"):
        vmap(bad)(x)
    count = 0

    def uneven(t):
        nonlocal count
        count += 1
        return t if count == 1 else t.rand_like(seed=3)

    with pytest.raises(ValueError, match="match"):
        vmap(uneven, randomness="same")(x)
    np.testing.assert_array_equal(vmap(Tensor.square)(x).numpy(), x.numpy() ** 2)


def test_torch_per_sample_reference():
    torch = pytest.importorskip("torch")
    x, w = data()
    f = torch.func.grad(lambda t, b: (t * b).square().sum(), argnums=1)
    expected = torch.func.vmap(f, in_dims=(0, None))(
        torch.tensor(x.numpy()), torch.tensor(w.numpy())
    )
    actual = vmap(grad(energy, 1), (0, None))(x, w)
    np.testing.assert_array_equal(actual.numpy(), expected.numpy())


def test_jax_per_sample_reference():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    x, w = data()
    x64 = jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
    with x64():
        f = jax.grad(lambda t, b: jnp.sum((t * b) ** 2), argnums=1)
        expected = jax.vmap(f, in_axes=(0, None))(x.numpy(), w.numpy())
        actual = vmap(grad(energy, 1), (0, None))(x, w)
        np.testing.assert_array_equal(actual.numpy(), expected)


def test_parameter_gradient_tree_retains_static_none_positions():
    x, w = data()
    params = {"weight": w, "scale": 2}

    def objective(item, p):
        return (item * p["weight"] * p["scale"]).sum()

    result = vmap(grad(objective, 1), (0, None))(x, params)
    assert result["scale"] is None
    np.testing.assert_array_equal(result["weight"].numpy(), 2 * x.numpy())


def test_jvp_commutes_with_mapping_and_per_sample_jacobians():
    from rivet.autograd import jacrev, jvp

    x, _ = data()
    u = x * 2
    expected = jvp(vmap(Tensor.square), x, u)
    actual = vmap(lambda t, v: jvp(Tensor.square, t, v))(x, u)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a.numpy(), b.numpy())
    local = vmap(jacrev(Tensor.square))(x).numpy()
    full = jacrev(vmap(Tensor.square))(x).numpy()
    for i in range(len(x)):
        np.testing.assert_array_equal(local[i], full[i, :, i, :])


def test_unmapped_opaque_generator_and_argument_identity():
    x, w = data()
    generator = Generator(7)

    def sample(t, rng, weights):
        assert rng is generator and weights is w
        return weights + t.rand_like(generator=rng)

    result = vmap(sample, (0, None, None), randomness="same")(x, generator, w)
    expected = w + x[0].rand_like(seed=7)
    np.testing.assert_array_equal(
        result.numpy(), expected.broadcast_to(x.shape).numpy()
    )
