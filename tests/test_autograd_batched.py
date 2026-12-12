"""A seed batch adds one leading axis to each output and each input."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import AutogradError, grad, vjp


def tensor(x):
    return Tensor.from_numpy(np.asarray(x, dtype=np.float64))


@pytest.mark.parametrize("chunk_size", [None, 1, 2, 3, 30])
def test_batched_single_output_has_exact_lane_order(chunk_size):
    x = tensor(np.arange(6.0).reshape(2, 3) / 5).require_grad()
    x.sum().backward()
    old = x.grad
    calls = 0

    def f(t):
        nonlocal calls
        calls += 1
        return t.sin().t()

    _, pull = vjp(f, x)
    seeds = tensor(np.arange(30.0).reshape(5, 2, 3)).t().require_grad()
    result = pull.batched(seeds, chunk_size=chunk_size)
    assert (
        result.shape == (5, 2, 3)
        and result.is_contiguous()
        and not result.requires_grad
    )
    expected = Tensor.stack([pull(seeds[i]) for i in range(5)])
    np.testing.assert_array_equal(result.numpy(), expected.numpy())
    np.testing.assert_array_equal(x.grad.numpy(), old.numpy())
    assert calls == 1 and seeds.grad is None
    assert pull.batched(Tensor.zeros((0, 3, 2), dtype=x.dtype)).shape == (0, 2, 3)


def test_structured_aliased_inputs_outputs_and_empty_branches():
    x = tensor([2.0, 3.0])

    def f(a, b, c):
        z = a * b
        return {"a": (z, z.square()), "b": [a, z], "empty": []}

    _, pull = vjp(f, x, x, Tensor.ones((), dtype="float32"))
    g = tensor(np.arange(12.0).reshape(2, 6)).t()
    seed = {"empty": [], "b": [g, -g], "a": (2 * g, g)}
    dx, dy, dz = pull.batched(seed, chunk_size=2)
    total = (1 + 2 * x.numpy() ** 2) * g.numpy()
    np.testing.assert_array_equal(dx.numpy(), x.numpy() * total + g.numpy())
    np.testing.assert_array_equal(dy.numpy(), x.numpy() * total)
    assert dz.shape == (6,) and dz.dtype == "float32"
    np.testing.assert_array_equal(dz.numpy(), np.zeros(6))
    with pytest.raises((ValueError, TypeError)):
        pull.batched({"b": g, "a": (g, g), "empty": []})


def test_batch_validation_recovery_and_concurrency():
    x = tensor(2.0)
    y = tensor(3.0)
    _, pull = vjp(lambda a, b: (a * b, a + b), x, y)
    g = tensor([1.0, 2.0, 3.0])
    for seeds in (
        (g, g[:2]),
        (x, g),
        (g, Tensor.ones((3,), dtype="float32")),
        (g, g.unsqueeze(1)),
        (g[:0], g),
    ):
        with pytest.raises(AutogradError) as error:
            pull.batched(seeds)
        assert error.value.kind == "SeedMismatch"
    with pytest.raises(ValueError, match="chunk_size"):
        pull.batched((g, g), chunk_size=0)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for k, (a, b) in enumerate(
            pool.map(lambda k: pull.batched((k * g, g), chunk_size=2), range(8))
        ):
            np.testing.assert_array_equal(a.numpy(), (3 * k + 1) * g.numpy())
            np.testing.assert_array_equal(b.numpy(), (2 * k + 1) * g.numpy())


def test_nested_batched_pullback_projects_seed_history():
    x = tensor([1.0, 2.0])
    seeds = tensor([[1.0, 2.0], [-3.0, 4.0], [5.0, 6.0]])

    def projected(t, s):
        _, pull = vjp(lambda a: a.square(), t)
        return pull.batched(s, chunk_size=2).sum()

    dx, ds = grad(projected, (0, 1))(x, seeds)
    np.testing.assert_array_equal(dx.numpy(), 2 * seeds.numpy().sum(axis=0))
    np.testing.assert_array_equal(
        ds.numpy(), np.broadcast_to(2 * x.numpy(), seeds.shape)
    )


@pytest.mark.parametrize("framework", ["jax", "torch", "finite_difference"])
def test_batched_multioutput_references(framework):
    rng = np.random.default_rng(888)
    x, y = rng.normal(size=(2, 2, 3))
    u, v = rng.normal(size=(2, 7, 2, 3))
    _, pb = vjp(lambda a, b: (a * b, a + b), tensor(x), tensor(y))
    dx, dy = pb.batched((tensor(u), tensor(v)), chunk_size=3)
    if framework == "finite_difference":
        a, b = rng.normal(size=(2, 2, 3))
        for h in (1e-5, 1e-6):
            product = ((x + h * a) * (y + h * b) - (x - h * a) * (y - h * b)) / (2 * h)
            plus = ((x + h * a + y + h * b) - (x - h * a + y - h * b)) / (2 * h)
            expected = (u * product + v * plus).sum(axis=(1, 2))
            actual = (dx.numpy() * a + dy.numpy() * b).sum(axis=(1, 2))
            np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-9)
        return
    if framework == "torch":
        torch = pytest.importorskip("torch")
        _, pullback = torch.func.vjp(
            lambda a, b: (a * b, a + b), torch.tensor(x), torch.tensor(y)
        )
        refs = torch.vmap(pullback)((torch.tensor(u), torch.tensor(v)))
    else:
        jax = pytest.importorskip("jax")
        import jax.numpy as jnp

        x64 = (
            jax.enable_x64
            if hasattr(jax, "enable_x64")
            else jax.experimental.enable_x64
        )
        with x64():
            _, pullback = jax.vjp(
                lambda a, b: (a * b, a + b), jnp.asarray(x), jnp.asarray(y)
            )
            refs = jax.vmap(pullback)((jnp.asarray(u), jnp.asarray(v)))
    for actual, reference in zip((dx, dy), refs, strict=True):
        np.testing.assert_allclose(actual.numpy(), reference, rtol=1e-13, atol=1e-15)


def test_batched_keeps_lanes_isolated_with_nonfinite_seeds():
    x = tensor([1.0, 2.0])
    _, pb = vjp(lambda t: t.square(), x)
    seeds = tensor([[np.inf, np.nan], [1.0, 2.0], [-0.0, 0.0]])
    old = pb.batched(seeds)
    np.testing.assert_array_equal(
        old.numpy(), [[np.inf, np.nan], [2.0, 8.0], [0.0, 0.0]]
    )
    with pytest.raises(ValueError, match="chunk_size"):
        pb.batched(seeds, chunk_size=-1)
    np.testing.assert_array_equal(pb.batched(seeds, chunk_size=1).numpy(), old.numpy())
