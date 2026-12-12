"""Activation recomputation, callback lifetime, random replay and nested reverse."""

import gc
import traceback
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from rivet import Generator, Tensor
from rivet.autograd import (
    AutogradError,
    checkpoint,
    checkpoint_sequential,
    grad,
    is_grad_enabled,
    jvp,
    no_grad,
    vjp,
    vmap,
)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_recompute_once_per_reverse_and_release_callback(dtype):
    calls = []

    class Block:
        def __call__(self, t):
            calls.append(is_grad_enabled())
            return t.sin().square()

    f = Block()
    ref = weakref.ref(f)
    x = Tensor([[0.2, 1.0], [-0.5, 0.8]], dtype=dtype).t().require_grad()
    y = checkpoint(f, x)
    del f
    gc.collect()
    assert ref() is not None and calls == [False]
    nodes = y.graph().nodes
    assert sorted(n.op for n in nodes) == ["checkpoint", "leaf"]
    assert sum(n.snapshot_bytes for n in nodes) == x.storage_bytes
    seed = Tensor([[1.0, 2.0], [3.0, 4.0]], dtype=dtype).t()
    expected = 2 * np.sin(2 * x.detach().numpy()) * seed.numpy()
    root = y + y
    for _ in range(2):
        gs = root.gradients(seed)
        np.testing.assert_allclose(
            gs.get(x).numpy(), expected, rtol=2e-7 if dtype == "float32" else 1e-14
        )
    assert calls == [False, True, True] and x.grad is None
    del y, root
    gc.collect()
    assert ref() is None


@pytest.mark.parametrize(
    ("policy", "counts", "saved"),
    [
        ("save", [1, 1, 1, 1], 4),
        ("fixed", [2, 2, 2, 2], 2),
        ("cost", [2, 2, 1, 2], 3),
    ],
)
def test_segment_policies(policy, counts, saved):
    x = Tensor(0.5, dtype="float64").require_grad()
    calls = [0] * 4

    def stage(i):
        def run(t):
            calls[i] += 1
            return t.sin()

        return run

    y = checkpoint_sequential(
        [stage(i) for i in range(4)],
        x,
        policy=policy,
        segment_size=2,
        costs=[1, 1, 7, 1],
        budget=2,
    )
    assert calls == [1] * 4
    assert sum(n.snapshot_bytes for n in y.graph().nodes) == saved * x.storage_bytes
    expected = grad(lambda t: t.sin().sin().sin().sin())(x)
    y.backward()
    np.testing.assert_array_equal(x.grad.numpy(), expected.numpy())
    assert calls == counts


def test_nested_checkpoint_and_random_replay_across_threads():
    x = Tensor.ones((4, 5), dtype="float64").t()
    rng = Generator(816)

    def block(t):
        g = t.rand_like(generator=rng)
        h = t.randn_like(generator=rng)
        return t * (g + h + rng.next_f64())

    def wrapped(t):
        return checkpoint(lambda row: checkpoint(block, row), t)

    expected, pb = vjp(wrapped, x)
    rng.next_u64()
    after = rng.state
    with ThreadPoolExecutor(max_workers=4) as pool:
        for dx in pool.map(pb, [x] * 16):
            np.testing.assert_array_equal(dx.numpy(), expected.numpy())
    assert rng.state == after


@pytest.mark.parametrize("outer", [False, True])
def test_vmap_and_checkpoint_replay_the_selected_random_stream(outer):
    x = Tensor.ones((4, 5), dtype="float64")
    rng = Generator(717)

    def noise(t):
        return t * t.rand_like(generator=rng)

    if outer:
        f = vmap(lambda t: checkpoint(noise, t), randomness="different")
    else:
        f = lambda t: checkpoint(vmap(noise, randomness="different"), t)
    y, pb = vjp(f, x)
    state = rng.state
    np.testing.assert_array_equal(pb(x).numpy(), y.numpy())
    assert rng.state == state


def test_entropy_and_seed_replay_all_tensor_distributions():
    x = Tensor.ones((4,), dtype="float64")
    gen = Generator(9)

    def f(t):
        p = Tensor.ones((4,), dtype="float64")
        rand = t.randn_like() + t.rand_like(seed=89)
        ints = Tensor.randint(1, 12, (4,), generator=gen)
        perm = Tensor.randperm(4, generator=gen)
        samples = p.multinomial(4, generator=gen, replacement=True)
        return t * (rand + (ints + perm + samples).astype(t.dtype))

    y, pb = vjp(lambda t: checkpoint(f, t), x)
    gen.set_state(12)
    np.testing.assert_array_equal(pb(x).numpy(), y.numpy())
    assert gen.state == 12


def test_replay_errors_are_atomic_and_keep_original_traceback():
    x = Tensor(2.0).require_grad()
    x.backward()
    old = x.grad
    calls = 0

    def unreliable(t):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise LookupError("replay interrupted")
        return t.square()

    y = checkpoint(unreliable, x)
    with pytest.raises(LookupError, match="replay interrupted") as error:
        y.backward()
    assert "unreliable" in [
        f.name for f in traceback.extract_tb(error.value.__traceback__)
    ]
    assert x.grad.same_storage(old) and old.item() == 1 and is_grad_enabled()
    y.backward()
    assert x.grad.item() == 5 and old.item() == 1
    with pytest.raises(TypeError):
        checkpoint(lambda _: object(), x)
    assert is_grad_enabled()


def test_replay_detects_changed_output_and_random_call_structure():
    x = Tensor(2.0).require_grad()
    rng = Generator(13)
    y = checkpoint(lambda t: t.unsqueeze(0) if is_grad_enabled() else t.square(), x)
    with pytest.raises(AutogradError, match="recomputed output"):
        y.backward()

    def changed(t):
        return t * (
            t.rand_like(generator=rng)
            if is_grad_enabled()
            else t.randn_like(generator=rng)
        )

    y = checkpoint(changed, x)
    before = rng.state
    with pytest.raises((RuntimeError, ValueError), match="random sampling"):
        y.backward()
    assert rng.state == before and x.grad is None

    def raw(t):
        return t * rng.next_f64() if is_grad_enabled() else t

    y = checkpoint(raw, x)
    with pytest.raises((RuntimeError, ValueError), match="random sampling"):
        y.backward()
    assert rng.state == before and x.grad is None


def test_identity_detach_and_captured_dependency_guards():
    x = Tensor(2.0).require_grad()
    captured = Tensor(4.0).require_grad()
    for f in (lambda t: captured, lambda t: t * captured):
        with pytest.raises(AutogradError, match="captured tracked"):
            checkpoint(f, x)
    assert checkpoint(lambda t: t, x).gradients().get(x).item() == 1
    assert checkpoint(lambda t: t.detach(), x).gradients().get(x).item() == 0
    assert checkpoint(lambda t: t * captured.detach(), x).gradients().get(x).item() == 4
    with no_grad():
        assert not checkpoint(lambda t: t, x).requires_grad
    assert not checkpoint(Tensor.sin, x.detach()).requires_grad
    with pytest.raises(ValueError, match="segment_size"):
        checkpoint_sequential([Tensor.sin], x, segment_size=0)
    with pytest.raises(ValueError, match="one cost"):
        checkpoint_sequential([Tensor.sin], x, costs=[1, 2], policy="cost")


def test_hessian_vector_and_forward_mode_against_finite_differences():
    x = Tensor([0.2, -0.7, 1.2], dtype="float64")
    u = Tensor([1.0, 2.0, -1.0], dtype=x.dtype)

    def f(t):
        return checkpoint(lambda z: z.sin().square(), t).sum()

    dx = grad(f)
    hv = grad(lambda t: dx(t).dot(u))(x)
    _, jv = jvp(f, x, u)
    for h in [1e-5, 1e-6]:
        plus, minus = x + h * u, x - h * u
        np.testing.assert_allclose(
            hv.numpy(), ((dx(plus) - dx(minus)) / (2 * h)).numpy(), rtol=1e-8, atol=1e-9
        )
        assert jv.item() == pytest.approx(
            (f(plus) - f(minus)).item() / (2 * h), rel=1e-8
        )


def test_torch_reference():
    torch = pytest.importorskip("torch")
    from torch.utils.checkpoint import checkpoint as torch_checkpoint

    x = Tensor([0.2, -0.7, 1.2], dtype="float64")
    ref = torch.tensor(x.numpy(), requires_grad=True)

    def block(t):
        return t.sin().square().sum()

    expected = torch.autograd.grad(
        torch_checkpoint(block, ref, use_reentrant=False), ref
    )[0]
    np.testing.assert_allclose(
        grad(lambda t: checkpoint(block, t))(x).numpy(), expected.numpy(), rtol=1e-14
    )


def test_jax_reference():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    x = Tensor([0.2, -0.7, 1.2], dtype="float64")
    x64 = jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
    with x64():
        expected = jax.grad(jax.checkpoint(lambda t: jnp.sum(jnp.sin(t) ** 2)))(
            x.numpy()
        )
    np.testing.assert_allclose(
        grad(lambda t: checkpoint(lambda z: z.sin().square().sum(), t))(x).numpy(),
        expected,
        rtol=1e-14,
    )
