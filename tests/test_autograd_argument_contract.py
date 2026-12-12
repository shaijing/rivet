"""Argument selection, tree metadata and integer tangent spaces interact."""

from dataclasses import dataclass

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import (
    AutogradError,
    Tangent,
    grad,
    linearize_symbolic,
    register_pytree_node,
    tree_flatten,
    unregister_pytree_node,
    value_and_grad,
)


def inputs():
    return Tensor([2.0, 3.0]).require_grad(), Tensor([1, 1, 0], dtype="int64")


def loss(x, ids, scale, y):
    return x.index_select(ids, 0).square().sum() + scale * y.sum()


@pytest.mark.parametrize("keywords_only", [False, True])
def test_ordered_aliases_static_gap_and_auxiliary_only_input(keywords_only):
    x, ids = inputs()
    x.sum().backward()
    before = x.grad
    calls = []

    def objective(a, indices, scale=3.0, *, b, unused):
        calls.append(scale)
        return loss(a, indices, scale, b), (unused.square(), indices)

    evaluate = value_and_grad(objective, (3, 0, 4), has_aux=True)
    if keywords_only:
        result = evaluate(unused=x, indices=ids, b=x, a=x)
    else:
        result = evaluate(x, ids, b=x, unused=x)
    (value, (aux, indices)), (db, da, du) = result
    assert value.item() == 37 and calls == [3.0]
    np.testing.assert_array_equal(db.numpy(), [3, 3])
    np.testing.assert_array_equal(da.numpy(), [4, 12])
    np.testing.assert_array_equal(du.numpy(), [0, 0])
    np.testing.assert_array_equal(aux.numpy(), [4, 9])
    assert not aux.requires_grad and indices.same_storage(ids)
    assert x.grad.same_storage(before)
    with pytest.raises(AutogradError) as error:
        grad(objective, 1, has_aux=True)(x, ids, b=x, unused=x)
    assert error.value.kind == "InvalidLeaf"
    for positions in [(), (0, 0)]:
        with pytest.raises(ValueError):
            grad(objective, positions, has_aux=True)
    with pytest.raises(ValueError):
        grad(objective, 2, has_aux=True)(x, ids, b=x, unused=x)
    assert calls == [3.0]


def test_symbolic_index_has_no_tangent_and_the_third_alias_is_unused():
    x, ids = inputs()
    _, linear = linearize_symbolic(
        lambda a, indices, b, unused: loss(a, indices, 3.0, b), x, ids, x, x
    )
    dy = linear(x.ones_like(), Tangent.NoTangent, x.ones_like(), Tangent.Zero)
    assert dy.item() == 22
    da, index_slot, db, unused = linear.transpose(Tensor(1.0))
    assert index_slot is Tangent.NoTangent and unused is Tangent.Unused
    np.testing.assert_array_equal(da.numpy(), [4, 12])
    np.testing.assert_array_equal(db.numpy(), [3, 3])
    with pytest.raises(AutogradError):
        linear(*(Tangent.Zero,) * 4)


def test_custom_tree_preserves_metadata_empty_children_and_alias_order():
    @dataclass
    class Bundle:
        label: str
        fields: tuple

    register_pytree_node(
        Bundle,
        lambda b: (b.fields, b.label),
        lambda label, fields: Bundle(label, fields),
    )
    try:
        x, ids = inputs()
        leaves, spec = tree_flatten(Bundle("train", (x, [], x, 3.0)))
        assert spec.aliases == (0, 0)

        def objective(bundle, *, indices):
            a, empty, b, scale = bundle.fields
            assert empty == []
            return loss(a, indices, scale, b)

        value, gradient = value_and_grad(objective)(
            indices=ids, bundle=spec.unflatten(leaves)
        )
    finally:
        unregister_pytree_node(Bundle)

    assert value.item() == 37 and gradient.label == "train"
    da, empty, db, scale = gradient.fields
    assert empty == [] and scale is None
    np.testing.assert_array_equal(da.numpy(), [4, 12])
    np.testing.assert_array_equal(db.numpy(), [3, 3])
    assert grad(lambda p: value)(()) == ()
