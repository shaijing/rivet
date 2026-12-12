"""Independent graph-level concurrency and serial-equivalence checks."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock, get_ident

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import (
    AutogradError,
    backward_many,
    custom_vjp,
    detect_anomaly,
    grad,
    gradients,
    parallel_backward,
    vjp,
)


def tensor(x):
    return Tensor.from_numpy(np.asarray(x, dtype=np.float64))


def branches(a, b):
    shared = a * b
    return tuple((shared * (i + 1)).sin() + shared.square() for i in range(12))


@pytest.mark.parametrize("workers", [1, 2, 4])
@pytest.mark.parametrize("deterministic", [True, False])
def test_shared_cached_graph_and_directional_derivatives(workers, deterministic):
    rng = np.random.default_rng(734)
    x = tensor(rng.uniform(-0.5, 0.5, (4, 3))).t()
    y = tensor(rng.uniform(-0.5, 0.5, (1, 4)))
    seeds = tuple(tensor(rng.normal(size=(4, 3))).t() for _ in range(12))
    _, pb = vjp(branches, x, y)
    expected = pb(seeds)

    # Python sum starts from an integer. A scalar Tensor is the differentiable identity.
    def objective(a, b):
        terms = [(z * g).sum() for z, g in zip(branches(a, b), seeds, strict=True)]
        return sum(terms[1:], terms[0])

    dx = grad(objective, (0, 1))
    second = grad(lambda a, b: dx(a, b)[0].sum(), (0, 1))
    first_reference = dx(x, y)
    second_reference = second(x, y)
    with parallel_backward(workers=workers, deterministic=deterministic):
        for actual, want in [
            (pb(seeds), expected),
            (dx(x, y), first_reference),
            (second(x, y), second_reference),
        ]:
            for g, ref in zip(actual, want, strict=True):
                if deterministic or workers == 1:
                    np.testing.assert_array_equal(g.numpy(), ref.numpy())
                else:
                    np.testing.assert_allclose(
                        g.numpy(), ref.numpy(), rtol=1e-12, atol=1e-12
                    )
        if deterministic:
            for _ in range(5):
                for g, ref in zip(pb(seeds), expected, strict=True):
                    assert g.numpy().tobytes() == ref.numpy().tobytes()


def test_multiple_roots_ancestors_hooks_replacement_and_retention():
    x, y = tensor(2.0).require_grad(), tensor(3.0).require_grad()
    shared = x * y
    shared.retain_grad()
    visits = []
    shared.register_hook(lambda g: visits.append(g.item()))
    shared.register_hook(lambda g: g * 2)
    shared.register_hook(lambda g: visits.append(g.item()))
    z = shared.square()
    roots = (z, shared, z, x)
    seeds = tuple(tensor(k) for k in (1.0, 2.0, 3.0, 4.0))
    with parallel_backward(4):
        dx, dy, dshared, dz = gradients(roots, (x, y, shared, z), seeds)
        assert [v.item() for v in (dx, dy, dshared, dz)] == [304, 200, 100, 4]
        assert x.grad is None and shared.grad is None
        backward_many(roots, seeds)
        assert [v.grad.item() for v in (x, y, shared)] == [304, 200, 100]
        old = x.grad
        total = shared.square() + shared
        assert total.gradients().get(x).item() == 78
        total.backward()
        assert x.grad.item() == 382 and old.item() == 304
    assert visits == [50, 100, 50, 100, 13, 26, 13, 26]


def test_parallel_worker_threads_and_thread_local_restoration():
    x = tensor(2.0).require_grad()
    roots = [x * (i + 1.0) for i in range(8)]
    first_two = Barrier(2, timeout=15)
    visited = set()
    lock = Lock()

    def observe(_):
        with lock:
            rendezvous = len(visited) < 2
            visited.add(get_ident())
        if rendezvous:
            first_two.wait()

    handles = [r.register_hook(observe) for r in roots]
    with parallel_backward(4):
        backward_many(roots, retain_graph=True)
        assert 2 <= len(visited) <= 4
        visited.clear()
        for handle in handles:
            assert handle.remove()
        record = roots[0].register_hook(lambda g: visited.add(get_ident()))
        with parallel_backward(1):
            backward_many(roots, retain_graph=True)
            assert visited == {get_ident()}
        visited.clear()
        backward_many(roots, retain_graph=True)
        assert len(visited) == 1 and get_ident() not in visited
        visited.clear()
    backward_many(roots)
    assert visited == {get_ident()}
    assert record.remove()
    assert x.grad.item() == 4 * sum(range(1, 9))
    assert not first_two.broken
    with pytest.raises(ValueError), parallel_backward(0):
        pass


def test_cancellation_prevents_partial_publication_and_recovers():
    x, y = tensor(2.0).require_grad(), tensor(3.0).require_grad()
    shared = x * y
    shared.retain_grad()
    left, right = shared + x, shared - y
    backward_many((left, right), retain_graph=True)
    old = [t.grad for t in (x, y, shared)]

    def fail(_):
        raise LookupError("worker hook failed")

    bad = left.register_hook(fail)
    with parallel_backward(4):
        with pytest.raises(LookupError, match="worker hook failed"):
            backward_many((left, right))
        assert bad.remove()
        with pytest.raises(AutogradError, match="seed"):
            backward_many((left, right), (tensor(1.0), tensor([1.0])))
        assert [t.grad.item() for t in (x, y, shared)] == [7.0, 3.0, 2.0]
        backward_many((right, left))
    assert [t.grad.item() for t in (x, y, shared)] == [14.0, 6.0, 4.0]
    assert [v.item() for v in old] == [7.0, 3.0, 2.0]


@pytest.mark.parametrize("kind", ["hook", "custom"])
def test_python_worker_callback_cannot_reenter_reverse(kind):
    unrelated = tensor(5.0).require_grad()
    z = unrelated.square()
    x = tensor(2.0).require_grad()

    def reenter(g):
        z.backward()
        return g

    if kind == "custom":

        @custom_vjp
        def identity(t):
            return t

        identity.defvjp(lambda t: (t, None), lambda _, g: (reenter(g),))
        bad = identity(x)
    else:
        bad = x.square()
        bad.register_hook(reenter)
    with parallel_backward(3):
        with pytest.raises(AutogradError) as error:
            backward_many((bad, x + 1, x.exp()))
        assert error.value.kind == "HigherOrderUnsupported"
        assert x.grad is unrelated.grad is None
        x.square().backward()
        assert x.grad.item() == 4.0


def test_opposite_root_orders_concurrent_publication():
    x, y = tensor(2.0).require_grad(), tensor(3.0).require_grad()
    shared = x * y
    left, right = shared + x, shared - y

    def run(i):
        roots = (left, right) if i % 2 else (right, left)
        with parallel_backward(2):
            backward_many(roots, retain_graph=True)
            return tuple(g.item() for g in gradients(roots, (x, y)))

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(run, range(32))) == [(7.0, 3.0)] * 32
    assert (x.grad.item(), y.grad.item()) == (224.0, 96.0)


def test_anomaly_in_one_branch_leaves_all_slots_unchanged():
    a, b = tensor(0.0).require_grad(), tensor(1.0).require_grad()
    with detect_anomaly():
        roots = (a.sqrt(), b.sin(), b.square())
    with parallel_backward(4):
        with pytest.raises(AutogradError, match="sqrt"):
            backward_many(roots)
        assert a.grad is b.grad is None
        b.square().backward()
        assert b.grad.item() == 2.0


def test_deep_chain_is_iterative_even_with_many_workers():
    x = tensor(1.0).require_grad()
    y = x
    for _ in range(2000):
        y = -y
    with parallel_backward(4):
        y.backward()
    assert x.grad.item() == 1.0


@pytest.mark.parametrize("framework", ["torch", "jax", "differences"])
def test_parallel_mixed_curvature_against_references(framework):
    rng = np.random.default_rng(297)
    x, y, u, v = rng.normal(size=(4, 2, 3))
    a, b = tensor(x.T).t(), tensor(y)
    h, k = tensor(u), tensor(v)

    def energy(t, s):
        z = t * s
        terms = [(z * i).sin().sum() for i in range(1, 9)]
        return sum(terms[1:], terms[0])

    df = grad(energy, (0, 1))

    def project(t, s):
        dx, dy = df(t, s)
        return (dx * h + dy * k).sum()

    with parallel_backward(4):
        first = df(a, b)
        second = grad(project, (0, 1))(a, b)
    if framework == "torch":
        torch = pytest.importorskip("torch")
        t, s = torch.tensor(x, requires_grad=True), torch.tensor(y, requires_grad=True)
        dx, dy = torch.autograd.grad(energy(t, s), (t, s), create_graph=True)
        curvature = torch.autograd.grad(
            (dx * torch.tensor(u) + dy * torch.tensor(v)).sum(), (t, s)
        )
        reference = tuple(z.detach().numpy() for z in (dx, dy, *curvature))
    elif framework == "jax":
        jax = pytest.importorskip("jax")
        import jax.numpy as jnp

        x64 = (
            jax.enable_x64
            if hasattr(jax, "enable_x64")
            else jax.experimental.enable_x64
        )
        with x64():

            def J(t, s):
                return sum(jnp.sin(t * s * i).sum() for i in range(1, 9))

            g = jax.grad(J, argnums=(0, 1))
            slopes, curvature = jax.jvp(
                g, (jnp.asarray(x), jnp.asarray(y)), (jnp.asarray(u), jnp.asarray(v))
            )
            reference = (*slopes, *curvature)
    else:
        for step in (1e-5, 1e-6):
            plus, minus = (a + h * step, b + k * step), (a - h * step, b - k * step)
            slope = (energy(*plus) - energy(*minus)).item() / (2 * step)
            np.testing.assert_allclose(
                slope, project(a, b).item(), rtol=1e-6, atol=1e-8
            )
            for actual, p, m in zip(second, df(*plus), df(*minus), strict=True):
                np.testing.assert_allclose(
                    actual.numpy(),
                    (p.numpy() - m.numpy()) / (2 * step),
                    rtol=1e-6,
                    atol=1e-8,
                )
        return
    for actual, expected in zip((*first, *second), reference, strict=True):
        np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-12, atol=1e-12)


def test_adversarial_cancellation_and_seed_snapshots_are_bitwise_stable():
    x = Tensor([1.0, -2.0, 3.0], dtype="float32")
    values = (1e20, 1.0, -1e20, 1e-3, -2.0, 1e12, -1e12, 0.125)
    _, pb = vjp(lambda t: tuple((t * c).sum() for c in values), x)
    seeds = tuple(Tensor(1.0, dtype="float32") for _ in values)
    expected = pb(seeds)
    original = expected.numpy().tobytes()
    for workers in (1, 2, 4):
        with parallel_backward(workers, deterministic=True):
            for _ in range(10):
                assert pb(seeds).numpy().tobytes() == original
    assert expected.numpy().tobytes() == original
    assert all(s.item() == 1.0 for s in seeds)


def test_disjoint_roots_visit_only_requested_branches_and_keep_old_slots():
    xs = [tensor(i + 0.25).require_grad() for i in range(12)]
    roots = [x.square() for x in xs]
    seen = []
    for i, x in enumerate(xs):
        x.register_hook(lambda g, i=i: seen.append(i))
    with parallel_backward(4):
        result = gradients(roots, [xs[10], xs[3], xs[10]])
        assert [g.item() for g in result] == [20.5, 6.5, 20.5]
        assert sorted(seen) == [3, 10]
        assert all(t.grad is None for t in xs)
        seen.clear()
        backward_many(roots, retain_graph=True)
        assert sorted(seen) == list(range(12))
        old = [x.grad for x in xs]
        backward_many(roots[::-1])
    assert [g.item() for g in old] == [2 * (i + 0.25) for i in range(12)]
    assert [t.grad.item() for t in xs] == [4 * (i + 0.25) for i in range(12)]
