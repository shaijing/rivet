"""Matrix-free derivative actions, their transposes and higher contractions."""

import math
from collections import OrderedDict

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import (
    AutogradError,
    Linearization,
    directional_derivative,
    grad,
    hessian_operator,
    jacobian_operator,
    vjp,
)


def tensor(x):
    return Tensor(x, dtype="float64")


def test_rectangular_jacobian_reuses_one_trace_for_both_actions():
    calls = []

    def f(x):
        calls.append(1)
        return {"pair": (x.square(), x.sum()), "tag": "vector"}

    x = tensor([2, -1]).require_grad()
    op = jacobian_operator(f, x)
    assert isinstance(op, Linearization)
    d = tensor([1, 3])
    result = op(d)
    assert result["tag"] is None
    values, total = result["pair"]
    np.testing.assert_array_equal(values.numpy(), [4, -6])
    assert total.item() == 4
    (pull,) = op.transpose({"tag": None, "pair": (tensor([5, 2]), tensor(3))})
    np.testing.assert_array_equal(pull.numpy(), [23, -1])
    np.testing.assert_array_equal(op(-d)["pair"][0].numpy(), [-4, 6])
    assert calls == [1]
    assert x.grad is None


def test_hessian_operator_preserves_parameter_trees_and_mixed_blocks():
    calls = []

    def loss(p, b):
        calls.append(1)
        return p["x"].square().sum() * b + b**3

    p = OrderedDict(x=tensor([2, -1]), config=["test", True])
    dp = OrderedDict(x=tensor([1, 3]), config=[None, None])
    op = hessian_operator(loss, p, tensor(3))
    assert isinstance(op, Linearization)
    db = tensor(2)
    for tree, bias in (op(dp, db), op.transpose((dp, db))):
        assert type(tree) is OrderedDict
        assert tree["config"] == [None, None]
        np.testing.assert_array_equal(tree["x"].numpy(), [14, 14])
        assert bias.item() == 34
    assert calls == [1]

    single = hessian_operator(lambda t: t["x"].square().sum(), p)
    result, stats = single.apply_with_stats(dp)
    assert stats.direct > 0
    assert result["config"] == [None, None]
    (adjoint,) = single.transpose(dp)
    for tree in (result, adjoint, single(dp)):
        np.testing.assert_array_equal(tree["x"].numpy(), [2, 6])


def test_captured_operators_and_pullback_are_differentiable_in_new_seeds():
    x = tensor(3)

    def cube(t):
        return t**3

    jac = jacobian_operator(cube, x)
    hes = hessian_operator(cube, x)
    _, pull = vjp(cube, x)
    for linear, factor in ((jac, 27), (hes, 18)):
        assert grad(linear)(tensor(7)).item() == factor
        assert grad(lambda s, op=linear: op.transpose(s)[0])(tensor(7)).item() == factor
    assert grad(pull)(tensor(7)).item() == 27
    assert grad(grad(lambda s: pull(s.square())))(tensor(7)).item() == 54


def test_differentiating_the_trace_point_and_direction_together():
    x = tensor(2)
    jac = grad(lambda t: jacobian_operator(Tensor.square, t)(t))
    hes = grad(lambda t: hessian_operator(lambda z: z**4, t)(t))
    contraction = grad(lambda t: directional_derivative(lambda z: z**4, t, t, t))
    # The inner results are 2t², 12t³ and 12t⁴.
    assert jac(x).item() == 8
    assert hes(x).item() == 144
    assert contraction(x).item() == 384


def test_high_order_contractions_accept_distinct_structured_directions():
    calls = []

    def f(p, b):
        calls.append(1)
        a = p["a"]
        return {"values": [a.square() * b.square(), a * b], "meta": p["name"]}

    def direction(a, b):
        return ({"name": None, "a": tensor(a)}, tensor(b))

    primals = ({"a": tensor(2), "name": "static"}, tensor(3))
    result = directional_derivative(
        f, primals, direction(1, 0), direction(0, 2), direction(2, 1)
    )
    assert calls == [1]
    assert result["meta"] is None
    assert [x.item() for x in result["values"]] == [64, 0]
    directions = [tensor(2)] * 9
    ninth = directional_derivative(Tensor.exp, tensor(0.5), *directions)
    assert ninth.item() == pytest.approx(math.exp(0.5) * 2**9, rel=1e-13)


def test_operator_validation_and_recovery():
    x = tensor([1, 2])
    with pytest.raises(AutogradError, match="scalar"):
        hessian_operator(Tensor.square, x)
    with pytest.raises(ValueError, match="at least one direction"):
        directional_derivative(Tensor.square, x)
    with pytest.raises(AutogradError):
        directional_derivative(Tensor.square, x, x, tensor(1))
    with pytest.raises(ValueError, match="seed"):
        directional_derivative(lambda p: p["x"], {"x": x}, {"other": x})

    def broken(t):
        raise LookupError("callback failure")

    for make in (jacobian_operator, hessian_operator):
        with pytest.raises(LookupError, match="callback failure"):
            make(broken, x)
    with pytest.raises(LookupError, match="callback failure"):
        directional_derivative(broken, x, x, x)
    np.testing.assert_array_equal(
        directional_derivative(Tensor.square, x, x).numpy(), [2, 8]
    )


def test_single_tuple_primal_keeps_its_own_tuple_layer():
    pair = tensor(1), tensor(2)
    op = hessian_operator(lambda t: t[0] * t[1], pair)
    assert tuple(v.item() for v in op(pair)) == (2, 1)
    (pull,) = op.transpose(pair)
    assert tuple(v.item() for v in pull) == (2, 1)


def test_actions_exceed_the_default_dense_result_budget():
    # A dense F64 matrix at this size would require 32 GiB.
    x = Tensor.ones((65536,), dtype="float64")
    for op in (
        jacobian_operator(Tensor.square, x),
        hessian_operator(lambda t: t.square().sum(), x),
    ):
        (adjoint,) = op.transpose(x)
        for result in (op(x), adjoint):
            assert result.shape == x.shape
            np.testing.assert_array_equal(result.numpy(), 2.0)
