"""Structured Python cotangents use one reusable multi-root Rust traversal."""

import gc
import traceback
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import AutogradError, Pullback, grad, is_grad_enabled, no_grad, vjp


def product_sum(x, y):
    return x * y, x + y


def test_repeated_seeds_threads_and_persistent_slots():
    calls = 0

    def f(a, b):
        nonlocal calls
        calls += 1
        assert a.is_leaf and b.is_leaf and is_grad_enabled()
        return product_sum(a, b)

    x, y = Tensor(2.0).require_grad(), Tensor(3.0).require_grad()
    x.backward()
    with no_grad():
        result, pb = vjp(f, x, y)
        assert not is_grad_enabled()
    assert isinstance(pb, Pullback) and isinstance(result, tuple)
    assert [value.item() for value in result] == [6.0, 5.0]
    assert all(not t.requires_grad for t in result)
    seeds = [(Tensor(float(i)), Tensor(float(2 - i))) for i in range(24)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, (dx, dy) in enumerate(pool.map(pb, seeds)):
            assert dx.item() == 3 * i + (2 - i)
            assert dy.item() == 2 * i + (2 - i)
            assert not dx.requires_grad and not dy.requires_grad
    assert calls == 1
    assert x.grad.item() == 1 and y.grad is None


def test_aliased_inputs_unused_arguments_and_ancestor_outputs():
    x = Tensor(2.0)

    def f(a, b, unused):
        z = a.square() * b
        return {"product": [z, z.square()], "again": (z, a), "empty": []}

    out, pb = vjp(f, x, x, x)
    assert list(out) == ["product", "again", "empty"]
    assert isinstance(out["product"], list) and isinstance(out["again"], tuple)
    assert out["product"][1].item() == 64
    # Mutating the returned containers must not alter the pullback schema.
    out["product"].clear()
    seeds = {
        "again": (Tensor(3.0), Tensor(4.0)),
        "empty": [],
        "product": [Tensor(1.0), Tensor(2.0)],
    }
    dx, dy, du = pb(seeds)
    dz = 1.0 + 2.0 * 16.0 + 3.0
    assert (dx.item(), dy.item(), du.item()) == (8.0 * dz + 4.0, 4.0 * dz, 0.0)


def test_input_count_controls_return_shape_and_scalar_seed():
    x, y = Tensor(2.0), Tensor(3.0)
    out, single = vjp(f=lambda t: t.square(), x=x)
    assert isinstance(single, Pullback) and isinstance(out, Tensor)
    assert single.apply_scalar().item() == 4.0
    _, one = vjp(lambda t: [t.square(), {"b": t}], x)
    assert one([Tensor(2.0), {"b": Tensor(5.0)}]).item() == 13.0
    _, many = vjp(lambda a, b: a * b, x, y)
    assert tuple(t.item() for t in many.apply_scalar()) == (3.0, 2.0)
    assert tuple(t.item() for t in many(Tensor(-2.0))) == (-6.0, -4.0)
    _, wrapped = vjp(lambda t: (t,), x)
    with pytest.raises(ValueError, match="scalar"):
        wrapped.apply_scalar()
    assert wrapped((Tensor(1.0),)).item() == 1.0


def test_invalid_seeds_do_not_poison_later_calls():
    x, y = Tensor(2.0), Tensor(3.0)
    _, pb = vjp(lambda a, b: {"values": [a * b], "sum": (a + b,)}, x, y)
    seed = Tensor(1.0)
    good = {"values": [seed], "sum": (seed,)}
    for bad in (
        [],
        {"sum": (seed,)},
        {"values": [seed], "unknown": (seed,)},
        {"values": [seed], "sum": [seed]},
        {"values": [seed], "sum": (seed, seed)},
        {"values": [seed], "sum": (None,)},
    ):
        with pytest.raises((TypeError, ValueError)):
            pb(bad)
    for wrong in [Tensor([1.0]), Tensor(1.0, dtype="float32")]:
        with pytest.raises(AutogradError) as caught:
            pb({"values": [seed], "sum": (wrong,)})
        assert caught.value.kind == "SeedMismatch"
    assert tuple(t.item() for t in pb(good)) == (4.0, 3.0)


def test_callback_errors_cycle_detection_and_lifetime():
    class Forward:
        def __call__(self, x, y):
            shared = [x * y]
            return shared, shared

    x, y = Tensor(2.0), Tensor(3.0)
    error = LookupError("vjp callback")

    def fail(a, b):
        raise error

    with no_grad():
        with pytest.raises(LookupError) as caught:
            vjp(fail, x, y)
        assert caught.value is error
        assert traceback.extract_tb(error.__traceback__)[-1].name == "fail"
        assert not is_grad_enabled()
    loop = []
    loop.append(loop)
    for invalid in [loop, [x, 5], {0: x}]:
        with pytest.raises((TypeError, ValueError)):
            vjp(lambda a, b, invalid=invalid: invalid, x, y)
    with pytest.raises(TypeError):
        vjp(product_sum, x, 2.0)
    assert is_grad_enabled()
    forward = Forward()
    ref = weakref.ref(forward)
    a, b = Tensor(2.0), Tensor(3.0)
    output, pb = vjp(forward, a, b)
    del forward, output
    gc.collect()
    assert ref() is None and not a.is_uniquely_owned() and not b.is_uniquely_owned()
    assert tuple(t.item() for t in pb(([Tensor(1.0)], [Tensor(2.0)]))) == (9.0, 6.0)
    del pb
    gc.collect()
    assert a.is_uniquely_owned() and b.is_uniquely_owned()


def test_nested_values_and_seed_histories():
    def projection(a, b, g):
        (product, _), pb = vjp(product_sum, a, b)
        dx, dy = pb((g, a))
        return product + dx + dy

    x, y, g = Tensor(2.0), Tensor(3.0), Tensor(5.0)
    # a*b + g*(a+b) + 2*a
    gradients = grad(projection, (2, 0, 1))(x, y, g)
    assert tuple(t.item() for t in gradients) == (5.0, 10.0, 7.0)
    escaped = []

    def capture(a):
        _, pb = vjp(product_sum, a, y)
        escaped.append(pb)
        return pb((g, a))[0]

    assert grad(capture)(x).item() == 1.0
    with pytest.raises(AutogradError) as caught:
        escaped[0]((g, x))
    assert caught.value.kind == "HigherOrderUnsupported"


def test_mixed_dtypes_empty_axes_and_detached_outputs():
    x = Tensor.zeros((0, 3), dtype="float32")
    y = Tensor(2.0, dtype="float64")
    constant = Tensor(4.0).require_grad()
    out, pb = vjp(lambda a, b: (a, b.square(), constant, b.detach()), x, y)
    assert all(not t.requires_grad for t in out)
    dx, dy = pb((x, Tensor(3.0), Tensor(5.0), Tensor(7.0)))
    assert dx.shape == (0, 3) and dx.dtype == "float32"
    assert dy.item() == 12.0 and constant.grad is None


@pytest.mark.parametrize("framework", ["torch", "jax"])
def test_broadcast_and_noncontiguous_seeds_against_frameworks(framework):
    rng = np.random.default_rng(245)
    a, b, u, v, s, t = (
        rng.normal(size=shape).T
        for shape in [(1, 3), (4, 1), (1, 3), (4, 1), (4, 3), (4, 3)]
    )

    def convert(value):
        return Tensor.from_numpy(value.T.copy()).t()

    x, y = convert(a), convert(b)
    _, pb = vjp(product_sum, x, y)
    dx, dy = pb((convert(s), convert(t)))
    if framework == "torch":
        torch = pytest.importorskip("torch")
        inputs = tuple(torch.tensor(p, requires_grad=True) for p in (a, b))
        expected = torch.autograd.grad(
            product_sum(*inputs), inputs, (torch.tensor(s), torch.tensor(t))
        )
    else:
        jax = pytest.importorskip("jax")
        x64 = (
            jax.enable_x64
            if hasattr(jax, "enable_x64")
            else jax.experimental.enable_x64
        )
        with x64():
            _, reference = jax.vjp(product_sum, a, b)
            expected = reference((s, t))
    for actual, reference in zip((dx, dy), expected, strict=True):
        np.testing.assert_allclose(actual.numpy(), reference, rtol=1e-12, atol=1e-12)
    projected = np.vdot(dx.numpy(), u) + np.vdot(dy.numpy(), v)

    def objective(step):
        p, q = product_sum(a + step * u, b + step * v)
        return np.vdot(p, s) + np.vdot(q, t)

    for h in (1e-5, 1e-6):
        np.testing.assert_allclose(
            projected, (objective(h) - objective(-h)) / (2 * h), rtol=1e-7, atol=1e-7
        )


@pytest.mark.parametrize("output", [(), {"empty": []}])
def test_empty_output_tree_has_unique_empty_cotangent(output):
    x, y = Tensor(2.0), Tensor(3.0)
    result, pull = vjp(lambda a, b: output, x, y)
    assert result == output
    assert [g.item() for g in pull(output)] == [0, 0]
    with pytest.raises(ValueError):
        pull.apply_scalar()
    with pytest.raises((ValueError, RuntimeError)):
        pull.batched(output)
    with pytest.raises((TypeError, ValueError)):
        pull(x)
