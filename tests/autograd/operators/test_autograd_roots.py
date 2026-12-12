"""A graph can have repeated roots, overlapping subgraphs and intermediate targets."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import AutogradError, backward_many, gradients


def test_ancestor_after_descendant_and_repeated_intermediate():
    x = Tensor(2.0).require_grad()
    z = x.square()
    child = z.square()
    roots = (child, z, child, x)
    seeds = tuple(Tensor(float(i)) for i in (1, 2, 3, 4))
    dx, dz, again, dc = gradients(roots, (x, z, z, child), seeds)
    assert [v.item() for v in (dx, dz, again, dc)] == [140, 34, 34, 4]
    assert x.grad is None
    backward_many(roots, seeds, retain_graph=True)
    old = x.grad
    assert old.item() == 140
    with pytest.raises(AutogradError) as err:
        backward_many(roots, (*seeds[:-1], Tensor([4.0])))
    assert err.value.kind == "SeedMismatch"
    assert x.grad.item() == 140
    backward_many(roots[::-1], seeds[::-1])
    assert x.grad.item() == 280 and old.item() == 140


def test_concurrent_opposite_root_order_and_failed_last_seed():
    a, b = Tensor(2.0).require_grad(), Tensor(3.0).require_grad()
    z = a * b
    left, right = z + a, z - b

    def run(i):
        roots = (left, right) if i % 2 else (right, left)
        if i % 3 == 0:
            with pytest.raises(AutogradError):
                backward_many(
                    roots, (None, Tensor.ones((), dtype="float32")), retain_graph=True
                )
        else:
            backward_many(roots, retain_graph=True)
        return tuple(g.item() for g in gradients(roots, (a, b, z)))

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(run, range(60))) == [(7.0, 3.0, 2.0)] * 60
    assert (a.grad.item(), b.grad.item()) == (280, 120)


@pytest.mark.parametrize("framework", ["torch", "jax"])
def test_seeded_shared_graph_against_frameworks(framework):
    rng = np.random.default_rng(719)
    x, y, s, t = (rng.normal(size=shape) for shape in [(3, 4), (1, 4), (4, 3), (3, 4)])
    a, b = Tensor.from_numpy(x).require_grad(), Tensor.from_numpy(y).require_grad()
    g = Tensor.from_numpy(s).t()
    z = a * b
    actual = gradients((z.sin(), z.square()), (a, b, z), (g, Tensor.from_numpy(t)))
    if framework == "torch":
        torch = pytest.importorskip("torch")
        u, v = torch.tensor(x, requires_grad=True), torch.tensor(y, requires_grad=True)
        w = u * v
        expected = [
            r.numpy()
            for r in torch.autograd.grad(
                (w.sin(), w.square()), (u, v, w), (torch.tensor(s.T), torch.tensor(t))
            )
        ]
    else:
        jax = pytest.importorskip("jax")
        import jax.numpy as jnp

        with jax.enable_x64():
            _, pb = jax.vjp(lambda w: (jnp.sin(w), w**2), jnp.asarray(x * y))
            (dz,) = pb((s.T, t))
            expected = (dz * y, (dz * x).sum(0, keepdims=True), dz)
    for result, ref in zip(actual, expected, strict=True):
        np.testing.assert_allclose(result.numpy(), ref, rtol=1e-12, atol=1e-14)
    assert a.grad is b.grad is None
