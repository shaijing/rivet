"""Custom node metadata, derivative trees and callback ownership."""

import gc
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import (
    AutogradError,
    Tangent,
    custom_jvp,
    custom_vjp,
    grad,
    hessian,
    hessian_operator,
    hvp,
    is_grad_enabled,
    jacfwd,
    jacobian_operator,
    jacrev,
    linearize,
    linearize_symbolic,
    no_grad,
    register_pytree_node,
    sgd_step,
    tree_flatten,
    unregister_pytree_node,
    value_and_grad,
    vjp,
    vmap,
)


@dataclass
class Pair:
    left: object
    right: object
    label: object


def flatten(node):
    return (node.left, node.right), node.label


def unflatten(label, children):
    assert type(children) is tuple
    return Pair(*children, label)


@contextmanager
def registered(split=flatten, join=unflatten):
    register_pytree_node(Pair, split, join)
    try:
        yield
    finally:
        unregister_pytree_node(Pair)


def pair(a, b, label="in"):
    return Pair(Tensor(a, dtype="float64"), Tensor(b, dtype="float64"), label)


def check(node, a, b, label="in"):
    assert type(node) is Pair and node.label == label
    assert (node.left.item(), node.right.item()) == (a, b)


def mapping(p):
    return Pair(p.left.square() * p.right, p.left + p.right, "out")


def test_nested_flatten_aliases_static_children_and_snapshot():
    x = Tensor(2.0)
    label = ("train", (True, 3, 1.5, b"v1", None))
    p = Pair({"layer": [x, Pair(x, 3.0, "child")]}, Tensor(4.0), label)
    with registered():
        leaves, spec = tree_flatten(p)
        assert leaves[0] is leaves[1] and spec.aliases == (0, 0, 2)
        assert spec.paths == ('$[0]["layer"][0]', '$[0]["layer"][1][0]', "$[1]")

        def energy(t):
            a, sub = t.left["layer"]
            return a.square() * sub.left + sub.right * t.right

        derivative = grad(energy)(p)
        a, sub = derivative.left["layer"]
        assert derivative.label == label and sub.label == "child"
        assert (a.item(), sub.left.item(), derivative.right.item()) == (8, 4, 3)
        assert sub.right is None
    p.left.clear()
    p.label = None
    restored = spec.unflatten(leaves)
    a, sub = restored.left["layer"]
    assert restored.label == label and sub.label == "child"
    assert a is sub.left and sub.right == 3.0


def test_value_and_grad_aux_and_reordered_arguments():
    p = pair(2, 3)
    x = Tensor(4.0)
    calls = []

    def energy(t, weight, *, scale):
        calls.append(1)
        prediction = mapping(t)
        return scale * weight * prediction.left, Pair(prediction, t, "metrics")

    with registered():
        ((value, aux), (dw, dp)) = value_and_grad(energy, (1, 0), has_aux=True)(
            p, x, scale=2
        )
        assert calls == [1] and (value.item(), dw.item()) == (96, 24)
        check(dp, 96, 32)
        assert aux.label == "metrics"
        check(aux.left, 12, 5, "out")
        check(aux.right, 2, 3)
        assert all(not t.requires_grad for t in tree_flatten(aux)[0])
        derivative, aux = grad(energy, has_aux=True)(p, x, scale=2)
        check(derivative, 96, 32)
        assert aux.label == "metrics" and calls == [1, 1]


def test_saved_rules_survive_replacement_and_concurrent_use():
    p = pair(2, 3)
    with registered():
        y, pull = vjp(mapping, p)
        _, push = linearize(mapping, p)
        _, symbolic = linearize_symbolic(mapping, p)
    check(y, 12, 5, "out")
    p.left = None
    with pytest.raises(TypeError):
        tree_flatten(p)

    def forbidden(*_):
        raise AssertionError("cached maps must use the original registration")

    def apply(i):
        check(push(pair(i, 1)), 12 * i + 4, i + 1, "out")
        cotangent = pair(i, 1, "out")
        check(pull(cotangent), 12 * i + 1, 4 * i + 1)
        (transposed,) = push.transpose(cotangent)
        check(transposed, 12 * i + 1, 4 * i + 1)

    apply(1)
    batch = pull.batched(pair([1, 2], [3, 4], "out"), chunk_size=1)
    assert batch.label == "in"
    np.testing.assert_array_equal(batch.left.numpy(), [15, 28])
    np.testing.assert_array_equal(batch.right.numpy(), [7, 12])
    with registered(forbidden, forbidden):
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(apply, range(12)))
        zeros = symbolic(Pair(Tangent.Zero, Tangent.Zero, "in"))
        assert zeros.label == "out" and zeros.left is zeros.right is Tangent.Zero
        check(symbolic(Pair(Tangent.Zero, Tensor(2.0), "in")), 8, 2, "out")


def test_output_tree_product_and_hessian_vector():
    p = pair(2, 3)
    with registered():
        for transform in (jacrev, jacfwd):
            jac = transform(mapping, chunk_size=1)(p)
            assert jac.label == "out"
            check(jac.left, 12, 4)
            check(jac.right, 1, 1)
        h = hessian(mapping, chunk_size=1)(p)
        assert h.label == "out" and h.left.label == h.right.label == "in"
        check(h.left.left, 6, 4)
        check(h.left.right, 4, 0)
        check(h.right.left, 0, 0)
        check(h.right.right, 0, 0)
        check(hvp(lambda t: mapping(t).left, p, pair(3, 5)), 38, 12)
        check(grad(lambda t: hessian(mapping)(t).left.left.right)(p), 2, 0)


def test_custom_jvp_output_and_custom_vjp_saved_nodes():
    @custom_vjp
    def f(x):
        return Pair(x.square(), x, "out")

    def forward(x):
        return f(x), Pair(x, {"coefficient": 3}, "residual")

    def backward(saved, seed):
        assert saved.label == "residual" and seed.label == "out"
        return saved.right["coefficient"] * saved.left * seed.left + seed.right

    f.defvjp(forward, backward)

    @custom_jvp
    def g(x):
        return Pair(x.square(), x, "out")

    @g.defjvp
    def tangent(primals, directions):
        (x,) = primals
        (d,) = directions
        return g(x), Pair(3 * x * d, d, "out")

    with registered():
        _, pull = vjp(f, Tensor(2.0))
        _, push = linearize(g, Tensor(2.0))
    assert pull(pair(4, 5, "out")).item() == 29
    check(push(Tensor(4.0)), 24, 4, "out")


def test_metadata_tree_and_seed_validation_then_retry():
    class Subclass(Pair):
        pass

    with registered():
        with pytest.raises(ValueError):
            register_pytree_node(Pair, flatten, unflatten)
        with pytest.raises(TypeError):
            tree_flatten(Subclass(Tensor(2.0), Tensor(3.0), "in"))
        for label in ([], {"key": 1}, Tensor(1.0), ("nested", [1])):
            with pytest.raises(TypeError):
                tree_flatten(pair(2, 3, label))
        cycle = pair(2, 3)
        cycle.right = [cycle]
        with pytest.raises(ValueError, match="acyclic"):
            tree_flatten(cycle)
        _, push = linearize(mapping, pair(2, 3))
        _, pull = vjp(mapping, pair(2, 3))
        for fn, label in ((push, "in"), (pull, "out"), (push.transpose, "out")):
            with pytest.raises(TypeError):
                fn((Tensor(1.0), Tensor(1.0)))
            with pytest.raises(ValueError):
                fn(pair(1, 1, "incorrect"))
            with pytest.raises(AutogradError) as exc:
                fn(pair([1.0], 1, label))
            assert exc.value.kind == "SeedMismatch"
        check(push(pair(1, 1)), 16, 2, "out")
        check(pull(pair(1, 1, "out")), 13, 5)
    with pytest.raises(ValueError):
        unregister_pytree_node(Pair)


@pytest.mark.parametrize("stage", ["flatten", "unflatten"])
def test_user_callback_errors_restore_recording_and_registration(stage):
    error = LookupError(stage)
    fail = True

    def split(node):
        if stage == "flatten" and fail:
            raise error
        return flatten(node)

    def join(meta, children):
        if stage == "unflatten" and fail:
            raise error
        return unflatten(meta, children)

    with registered(split, join), no_grad():
        transform = grad(lambda t: mapping(t).left)
        with pytest.raises(LookupError) as caught:
            transform(pair(2, 3))
        assert caught.value is error and not is_grad_enabled()
        fail = False
        check(transform(pair(2, 3)), 12, 4)
        assert not is_grad_enabled()
    assert is_grad_enabled()


def test_custom_nodes_and_callback_lifetimes():
    class Codec:
        def split(self, node):
            return flatten(node)

        def join(self, label, children):
            return unflatten(label, children)

    class Forward:
        def __call__(self, p):
            return mapping(p)

    codec, fn, p = Codec(), Forward(), pair(2, 3)
    ref, callback, instance = map(weakref.ref, (codec, fn, p))
    with registered(codec.split, codec.join):
        leaves, spec = tree_flatten(p)
        _, linear = linearize(fn, p)
    del fn, p, codec
    gc.collect()
    assert ref() is not None and callback() is None and instance() is None
    check(spec.unflatten(leaves), 2, 3)
    del spec
    check(linear(pair(1, 1)), 16, 2, "out")
    del linear
    gc.collect()
    assert ref() is None


def test_mapped_custom_parameters_and_functional_update():
    with registered():
        p = pair([1.0, 2.0, -3.0], 4.0)
        derivative = grad(lambda t: mapping(t).left)
        batch = vmap(derivative, in_axes=((0, None),))(p)
        assert batch.label == "in"
        np.testing.assert_array_equal(batch.left.numpy(), [8, 16, -24])
        np.testing.assert_array_equal(batch.right.numpy(), [1, 4, 9])
        p = pair(2, 3)
        result, velocity = sgd_step(p, derivative(p), Tensor(0.125))
        check(result, 0.5, 2.5)
        check(velocity, 12, 4)


def test_variable_arity_rejects_wrong_seed_and_malformed_callback():
    def split(node):
        if node.right is None:
            return (node.left,), node.label
        return flatten(node)

    with registered(split):
        _, pull = vjp(mapping, pair(2, 3))
        with pytest.raises(ValueError):
            pull(Pair(Tensor(1.0), None, "out"))
        check(pull(pair(1, 1, "out")), 13, 5)
    with (
        registered(lambda node: (node.left,)),
        pytest.raises(TypeError, match="flatten"),
    ):
        tree_flatten(pair(2, 3))
    with registered(join=lambda label, children: children):
        leaves, spec = tree_flatten(pair(2, 3))
        with pytest.raises(TypeError, match="unflatten"):
            spec.unflatten(leaves)


def test_registration_contract_and_metadata_types():
    with pytest.raises(TypeError):
        register_pytree_node(Pair, None, unflatten)
    with pytest.raises(TypeError):
        register_pytree_node(Pair, flatten, "unflatten")
    for builtin in (Tensor, tuple, list, dict):
        with pytest.raises(ValueError):
            register_pytree_node(builtin, flatten, unflatten)
    with registered():
        _, push = linearize(mapping, pair(2, 3, ("tag", (1,))))
        for value in (True, 1.0):
            with pytest.raises(ValueError, match="metadata"):
                push(pair(1, 1, ("tag", (value,))))
        check(push(pair(1, 1, ("tag", (1,)))), 16, 2, "out")


@pytest.mark.parametrize(
    "snapshot",
    [
        tree_flatten,
        vjp,
        linearize,
        linearize_symbolic,
        jacobian_operator,
        hessian_operator,
    ],
)
def test_callback_owning_its_snapshot_is_collectible(snapshot):
    class Codec:
        def split(self, node):
            return flatten(node)

    codec = Codec()
    ref = weakref.ref(codec)
    with registered(codec.split):
        p = pair(2, 3)
        if snapshot is tree_flatten:
            _, codec.snapshot = tree_flatten(p)
        elif snapshot in (jacobian_operator, hessian_operator):
            codec.snapshot = snapshot(lambda t: mapping(t).left, p)
        else:
            _, codec.snapshot = snapshot(lambda t: mapping(t).left, p)
    del codec
    gc.collect()
    assert ref() is None
