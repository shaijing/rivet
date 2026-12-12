"""Independent gradient snapshots and reverse queries on existing graphs."""

from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, localcontext

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import (
    AutogradError,
    Gradients,
    backward_many,
    grad,
    gradients,
    no_grad,
)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_collection_uses_logical_identity_and_immutable_snapshots(dtype):
    x = Tensor.ones((2, 2), dtype=dtype)
    y = x.t()
    assert x.same_storage(y)
    values = Gradients()
    assert values.is_empty() and len(values) == values.len() == 0
    assert x not in values and values.get(x) is None and values.remove(y) is None
    g = Tensor([[1.0, 2.0], [3.0, 4.0]], dtype=dtype).t()
    values.accumulate(x, g)
    assert x in values and values.contains(x) and y not in values
    old = values.get(x)
    assert old.same_storage(g)
    values.accumulate(x, x)
    values.accumulate(y, g)
    assert len(values) == 2 and not values.is_empty()
    np.testing.assert_array_equal(values.get(x).numpy(), g.numpy() + 1)
    removed = values.remove(y)
    assert removed.same_storage(g) and y not in values and x in values
    values.clear()
    assert not values and values.get(x) is None
    np.testing.assert_array_equal(old.numpy(), g.numpy())
    np.testing.assert_array_equal(removed.numpy(), g.numpy())


def test_collection_rejects_broadcast_and_dtype_mismatches_without_mutation():
    x = Tensor.ones((2, 1))
    values = Gradients()
    values.accumulate(x, x)
    old = values.get(x)
    for bad in (Tensor.ones(()), Tensor.ones(x.shape, dtype="float64")):
        with pytest.raises(AutogradError) as exc:
            values.accumulate(x, bad)
        assert exc.value.kind == "SeedMismatch"
        assert exc.value.op == "Gradients.accumulate"
        assert "shape [2, 1]" in exc.value.reason and "float32" in exc.value.reason
        assert old.same_storage(values.get(x))
    for dtype in ("int64", "float16", "bfloat16"):
        invalid = Tensor.ones((2, 1), dtype=dtype)
        with pytest.raises(AutogradError) as exc:
            values.accumulate(invalid, invalid)
        assert exc.value.kind == "BackwardUnsupported"
        assert invalid not in values
    assert len(values) == 1


def test_collection_accumulates_tracked_values_and_serializes_writes():
    key = Tensor(2.0)

    def loss(t):
        values = Gradients()
        values.accumulate(key, t.square())
        values.accumulate(key, t)
        return values.remove(key)

    assert grad(loss)(key).item() == 5
    shared = Gradients()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: shared.accumulate(key, key), range(64)))
    assert shared.get(key).item() == 128


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_leaf_queries_preserve_slots_and_accept_noncontiguous_seeds(dtype):
    x = Tensor([[1.0, 4.0], [2.0, 3.0]], dtype=dtype).t().require_grad()
    y = x.detach().require_grad()
    assert x.same_storage(y)
    x.sum().backward()
    snapshot = x.grad
    mid = x.square()
    out = mid + 3 * y
    seed = Tensor([[1.0, 2.0], [3.0, 4.0]], dtype=dtype).t()
    assert not seed.is_contiguous()
    with pytest.raises(AutogradError) as exc:
        out.gradients()
    assert exc.value.kind == "SeedMismatch"
    with no_grad():
        values = out.gradients(seed=seed)
    assert isinstance(values, Gradients) and len(values) == 2
    assert mid not in values and out not in values
    dx = values.get(x)
    expected = 2 * x.detach().numpy() * seed.numpy()
    np.testing.assert_array_equal(dx.numpy(), expected)
    np.testing.assert_array_equal(values.get(y).numpy(), 3 * seed.numpy())
    assert y.grad is None and x.grad.same_storage(snapshot)
    assert not dx.requires_grad
    assert isinstance(gradients(out, x, seed), tuple)
    np.testing.assert_array_equal(gradients(out, x, seed)[0].numpy(), expected)
    out.backward(seed)
    np.testing.assert_array_equal(x.grad.numpy(), 1 + expected)
    np.testing.assert_array_equal(dx.numpy(), expected)


def test_nonleaf_and_unused_targets_in_requested_order():
    x = Tensor(2.0).require_grad()
    u = x.square()
    v = u.square()
    unrelated = Tensor.zeros((3, 0), dtype=x.dtype).require_grad()
    untracked = Tensor(1.0, dtype=x.dtype)
    inputs = [u, unrelated, x, v, u, untracked]
    with pytest.raises(ValueError, match="unused"):
        gradients(v, inputs)
    result = gradients(v, inputs, unused="none")
    assert [None if g is None else g.item() for g in result] == [
        8,
        None,
        32,
        1,
        8,
        None,
    ]
    assert result[0].same_storage(result[4])
    result = gradients(v, inputs, unused="zero")
    assert result[1].shape == unrelated.shape and result[1].dtype == unrelated.dtype
    assert result[5].item() == 0
    assert gradients(v, x)[0].item() == 32
    assert gradients(x, x)[0].item() == 1
    assert all(t.grad is None for t in inputs)


def graph():
    a = Tensor([1.0, 2.0], dtype="float64").require_grad()
    b = Tensor([3.0, -4.0], dtype="float64").require_grad()
    u = a * b
    v = u.square().sum()
    seeds = tuple(Tensor(t, dtype=a.dtype) for t in ([0.5, -2.0], 2.0, [-0.25, 1.0]))
    return (u, v, u), (u, a, v, b, u), seeds


def test_ancestral_and_duplicate_roots_in_both_orders():
    roots, inputs, seeds = graph()
    expected = ([12.25, -33.0], [36.75, 132.0], 2.0, [12.25, -66.0], [12.25, -33.0])
    for out, gs in ((roots, seeds), (roots[1:], seeds[1:])):
        forward = gradients(out, inputs, gs)
        reverse = gradients(out[::-1], inputs, gs[::-1])
        for a, b in zip(forward, reverse, strict=True):
            np.testing.assert_array_equal(a.numpy(), b.numpy())
    for g, reference in zip(gradients(roots, inputs, seeds), expected, strict=True):
        np.testing.assert_array_equal(g.numpy(), reference)
    assert all(t.grad is None for t in inputs)
    backward_many(roots, seeds, retain_graph=True)
    _, a, v, b, u = inputs
    np.testing.assert_array_equal(a.grad.numpy(), expected[1])
    np.testing.assert_array_equal(b.grad.numpy(), expected[3])
    assert u.grad is None and v.grad is None
    previous = a.grad
    backward_many(roots, seeds)
    np.testing.assert_array_equal(a.grad.numpy(), previous.numpy() * 2)
    np.testing.assert_array_equal(previous.numpy(), expected[1])


def test_implicit_scalar_seeds_and_invalid_last_seed_are_atomic():
    x = Tensor(3.0).require_grad()
    y = Tensor([1.0, 2.0], dtype=x.dtype).require_grad()
    outputs = [x.square(), y.square()]
    g = y.ones_like()
    backward_many(outputs, (None, g), retain_graph=True)
    assert x.grad.item() == 6
    np.testing.assert_array_equal(y.grad.numpy(), [2, 4])
    for bad in (None, Tensor(1.0), Tensor.ones((2,), dtype="float32")):
        with pytest.raises(AutogradError) as exc:
            backward_many(outputs, (None, bad))
        assert exc.value.kind == "SeedMismatch"
        assert x.grad.item() == 6
        np.testing.assert_array_equal(y.grad.numpy(), [2, 4])
    with pytest.raises(AutogradError) as exc:
        backward_many([outputs[0], y.detach()], (None, g))
    assert exc.value.kind == "NoGraph"
    assert x.grad.item() == 6
    backward_many(x, retain_graph=True)
    backward_many([x, x], [])
    assert x.grad.item() == 9


def test_direct_validation_and_recovery():
    x = Tensor(2.0).require_grad()
    for invalid in (
        lambda: gradients([], x),
        lambda: gradients(x, []),
        lambda: gradients(x, x, [None, None]),
        lambda: gradients(x, x, unused="ignore"),
        lambda: backward_many([]),
    ):
        with pytest.raises(ValueError):
            invalid()
    for invalid in (
        lambda: gradients([x, 1], x),
        lambda: gradients(x, [None]),
        lambda: gradients(x, x, (1.0,)),
        lambda: backward_many([x, None]),
    ):
        with pytest.raises(TypeError):
            invalid()
    with pytest.raises(AutogradError) as exc:
        gradients(x.detach(), x, unused="none")
    assert exc.value.kind == "NoGraph"
    assert gradients(x.square(), x)[0].item() == 4 and x.grad is None


def test_escaped_seed_and_nested_direct_queries_rejected():
    x = Tensor(2.0).require_grad()
    escaped = []
    grad(lambda t: escaped.append(t) or t.square())(x)
    for invalid in (
        lambda: grad(lambda t: gradients(t.square(), t)[0])(x),
        lambda: gradients(x, x, escaped[0]),
        lambda: x.gradients(escaped[0]),
        lambda: backward_many(x, escaped[0]),
    ):
        with pytest.raises(AutogradError) as exc:
            invalid()
        assert exc.value.kind == "HigherOrderUnsupported"
    assert x.grad is None
    assert x.gradients(escaped[0].detach()).get(x).item() == 2


def test_concurrent_queries_share_the_graph_without_accumulating():
    roots, inputs, seeds = graph()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for values in pool.map(lambda _: gradients(roots, inputs, seeds), range(32)):
            np.testing.assert_array_equal(values[1].numpy(), [36.75, 132.0])
        list(
            pool.map(lambda _: backward_many(roots, seeds, retain_graph=True), range(8))
        )
    np.testing.assert_array_equal(inputs[1].grad.numpy(), [294, 1056])
    np.testing.assert_array_equal(inputs[3].grad.numpy(), [98, -528])


def test_direct_torch_reference():
    torch = pytest.importorskip("torch")
    roots, inputs, seeds = graph()
    a, b = (
        torch.tensor(t.detach().numpy(), requires_grad=True)
        for t in (inputs[1], inputs[3])
    )
    u = a * b
    v = u.square().sum()
    expected = torch.autograd.grad(
        (u, v, u), (u, a, v, b, u), tuple(torch.tensor(t.numpy()) for t in seeds)
    )
    for g, ref in zip(gradients(roots, inputs, seeds), expected, strict=True):
        np.testing.assert_array_equal(g.numpy(), ref.numpy())


def test_direct_jax_reference():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    roots, inputs, seeds = graph()

    # Add zero perturbations at intermediate nodes to query their cotangents.
    def f(a, b, du, dv):
        u = a * b + du
        return u, (u * u).sum() + dv, u

    x64 = jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
    with x64():
        _, pb = jax.vjp(
            f,
            inputs[1].detach().numpy(),
            inputs[3].detach().numpy(),
            jnp.zeros(2),
            jnp.array(0.0),
        )
        da, db, du, dv = pb(tuple(jnp.array(t.numpy()) for t in seeds))
        expected = (du, da, dv, db, du)
        for g, ref in zip(gradients(roots, inputs, seeds), expected, strict=True):
            np.testing.assert_array_equal(g.numpy(), ref)


def test_joint_directional_difference_and_reuse_after_query_failure():
    roots, inputs, seeds = graph()
    u, a, v, b, _ = inputs
    da, db = gradients(roots, [a, b], seeds)
    va = Tensor([0.3, -0.4], dtype=a.dtype)
    vb = Tensor([1.5, -0.25], dtype=b.dtype)

    # Evaluate the reference objective above F64 precision. The value
    # is ~150 and its central difference at h=1e-6 is only ~1e-5.
    def objective(h):
        total = Decimal(0)
        for x, y, dx, dy, g1, g3 in zip(
            a.detach().numpy(),
            b.detach().numpy(),
            va.numpy(),
            vb.numpy(),
            seeds[0].numpy(),
            seeds[2].numpy(),
            strict=True,
        ):
            t = (Decimal(float(x)) + h * Decimal(float(dx))) * (
                Decimal(float(y)) + h * Decimal(float(dy))
            )
            total += t * (Decimal(float(g1)) + Decimal(float(g3))) + t**2 * Decimal(
                seeds[1].item()
            )
        return total

    slope = (da.dot(va) + db.dot(vb)).item()
    with localcontext() as ctx:
        ctx.prec = 60
        for h in (Decimal("1e-5"), Decimal("1e-6")):
            numeric = (objective(h) - objective(-h)) / (2 * h)
            assert slope == pytest.approx(float(numeric), rel=1e-9)
    with pytest.raises(AutogradError):
        gradients(roots, inputs, [seeds[0], None, seeds[1]])
    np.testing.assert_array_equal(gradients(roots, a, seeds)[0].numpy(), da.numpy())
    assert all(t.grad is None for t in (u, a, v, b))
