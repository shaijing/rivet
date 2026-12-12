"""Exclusive workspace additions must leave all visible aliases untouched."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import AutogradError, backward_many, grad, gradients, vjp


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("layout", ["dense", "transpose", "broadcast", "offset"])
def test_seed_views_and_repeated_root_snapshots(dtype, layout):
    storage = Tensor.from_numpy(np.arange(17, dtype=dtype))
    dense = storage[:16].view((4, 4))
    g = {
        "dense": dense,
        "transpose": dense.t(),
        "broadcast": dense[:1].broadcast_to((4, 4)),
        "offset": storage[1:].view((4, 4)),
    }[layout]
    original = storage.numpy().copy()
    seed = g.numpy().copy()
    x = Tensor.ones((4, 4), dtype=dtype).require_grad()
    x.backward(g)
    first = x.grad
    assert first.same_storage(g)
    y = x.square()
    z = y + x
    dy, dx = gradients((z, y, y), (y, x), (g, g, g))
    np.testing.assert_array_equal(dy.numpy(), 3 * seed)
    np.testing.assert_array_equal(dx.numpy(), 7 * seed)
    backward_many((z, y, y), (g, g, g))
    second = x.grad
    np.testing.assert_array_equal(second.numpy(), 8 * seed)
    with pytest.raises(AutogradError):
        backward_many((z, y), (g, dense[0]))
    assert x.grad.same_storage(second)
    x.zero_grad()
    np.testing.assert_array_equal(storage.numpy(), original)
    np.testing.assert_array_equal(first.numpy(), seed)
    np.testing.assert_array_equal(second.numpy(), 8 * seed)
    np.testing.assert_array_equal(dy.numpy(), 3 * seed)
    np.testing.assert_array_equal(dx.numpy(), 7 * seed)


def test_concurrent_leaf_updates_cannot_modify_previous_snapshots():
    x = Tensor.ones((16, 16), dtype="float64").require_grad()
    y = x.square()
    g = x.ones_like()
    y.backward(g, retain_graph=True)
    snapshot = x.grad
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda seed: y.backward(seed, retain_graph=True), [g] * 24))
    np.testing.assert_array_equal(snapshot.numpy(), np.full(x.shape, 2.0))
    np.testing.assert_array_equal(x.grad.numpy(), np.full(x.shape, 50.0))
    np.testing.assert_array_equal(g.numpy(), np.ones(x.shape))


def test_tracked_operand_fallback_preserves_second_order_terms():
    x = Tensor([0.5, 1.25, -2.0], dtype="float64")
    scale = Tensor([0.25, 0.75, 3.0], dtype=x.dtype)
    direction = Tensor([0.25, -0.5, 2.0], dtype=x.dtype)

    def projection(t, seed):
        _, pb = vjp(lambda z: z.square() + z, t)
        return pb(seed).dot(direction)

    dx, dg = grad(projection, (0, 1))(x, scale)
    np.testing.assert_array_equal(dx.numpy(), 2 * scale.numpy() * direction.numpy())
    np.testing.assert_array_equal(dg.numpy(), (2 * x.numpy() + 1) * direction.numpy())
