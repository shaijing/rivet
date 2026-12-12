"""A failed backward must leave all slots and root reservations reusable."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import (
    AutogradError,
    backward_many,
    detect_anomaly,
    graph,
    parallel_backward,
)


@pytest.mark.parametrize("workers,deterministic", [(1, True), (4, True), (4, False)])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_leaf_hook_sees_reduced_delta_before_atomic_publication(
    workers, deterministic, dtype
):
    def tensor(data):
        return Tensor(data, dtype=dtype)

    x = tensor([1.0, 2.0]).require_grad()
    b = tensor(3.0).require_grad()
    (x.sum() + b).backward()
    old_x, old_b = x.grad, b.grad
    z = x * x + b
    z.retain_grad()
    left, right = (z * x).sum(), (z * z).sum()
    roots = left, right, left
    seeds = tuple(tensor(k) for k in [2.0, -1.0, 1.0])
    # Each square saves one coefficient. z*x saves both inputs.
    snapshots = sum(node.snapshot_bytes for node in graph(roots).nodes)
    assert snapshots == 8 * np.dtype(dtype).itemsize

    observed = []

    def fail(delta):
        observed.append(delta.numpy().copy())
        raise LookupError("reject reduced leaf")

    with parallel_backward(workers, deterministic=deterministic):
        hook = x.register_hook(fail)
        with pytest.raises(LookupError, match="reject reduced leaf"):
            backward_many(roots, seeds)
        assert hook.remove()
        # L = 3 sum(z*x) - sum(z*z), dz = 3x - 2z, dx = 3z + 2x*dz.
        np.testing.assert_array_equal(observed, [[2.0, -11.0]])
        np.testing.assert_array_equal(x.grad.numpy(), [1.0, 1.0])
        assert b.grad.item() == 1 and z.grad is None

        for n in (1, 2):
            backward_many(roots, seeds, retain_graph=n == 1)
            np.testing.assert_array_equal(x.grad.numpy(), [1 + 2 * n, 1 - 11 * n])
            assert b.grad.item() == 1 - 13 * n
            np.testing.assert_array_equal(z.grad.numpy(), [-5 * n, -8 * n])

    for t in (x, b, z):
        t.zero_grad()
        assert t.grad is None
    for root in (left, right):
        with pytest.raises(AutogradError) as error:
            root.backward()
        assert error.value.kind == "Consumed"
    np.testing.assert_array_equal(old_x.numpy(), [1.0, 1.0])
    assert old_b.item() == 1
    (x * x + b).sum().backward()
    np.testing.assert_array_equal(x.grad.numpy(), [2.0, 4.0])
    assert b.grad.item() == 2 and z.grad is None


@pytest.mark.parametrize("workers", [1, 4])
def test_last_slot_overflow_rolls_back_prepared_updates_and_allows_retry(workers):
    a, b, c = (Tensor(float(i)).require_grad() for i in (1, 2, 3))
    limit = Tensor(float(np.finfo(np.float64).max))
    a.square().backward()
    c.backward(limit)
    # Only the final persistent add overflows. All new deltas are finite.
    roots = a + b, c + c
    seeds = Tensor(1.0), Tensor(limit.item() / 2)
    with parallel_backward(workers), detect_anomaly():
        with pytest.raises(AutogradError, match="persistent accumulation"):
            backward_many(roots, seeds)
        assert a.grad.item() == 2 and c.grad.item() == limit.item()
        assert b.grad is None
        c.zero_grad()
        backward_many(roots, seeds)
    assert a.grad.item() == 3 and c.grad.item() == limit.item()
    assert b.grad.item() == 1
