"""Whole-array vmap dispatch for both traced calls and concrete Programs."""

from collections import OrderedDict

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import Expr, TensorSpec, grad, make_ir, vmap


@pytest.mark.parametrize("size", [0, 1, 32, 1024])
def test_one_lane_trace_per_program_map(size):
    calls = []

    def lane(x, w):
        calls.append((isinstance(x, Expr), x.shape, w.shape))
        return (x * w).square().sum()

    x = np.arange(size * 4, dtype="float64").reshape(size, 4)
    w = np.array([1.0, -2.0, 3.0, 4.0])
    inputs = (Tensor.from_numpy(x), Tensor.from_numpy(w))
    expected = ((x * w) ** 2).sum(axis=1)
    mapped = vmap(lane, (0, None), strategy="program")
    np.testing.assert_array_equal(mapped(*inputs).numpy(), expected)
    assert calls == [(True, (4,), (4,))]

    program = make_ir(lane, TensorSpec((4,)), inputs[1])
    direct = vmap(program, (0, None))
    for _ in range(2):
        np.testing.assert_array_equal(direct(*inputs).numpy(), expected)
    assert len(calls) == 2

    traced = make_ir(vmap(lane, (0, None)), *inputs)
    assert len(calls) == 3
    np.testing.assert_array_equal(traced(*inputs).numpy(), expected)
    np.testing.assert_array_equal(traced.optimized()(*inputs).numpy(), expected)
    assert len(calls) == 3


def test_nested_maps_inline_one_trace_across_nonleading_axes():
    calls = []

    def lane(x):
        calls.append(x.shape)
        return x.sin(), x.square().sum()

    mapped = vmap(vmap(lane, -1, (-1, 0)), 1, (1, -1))
    # Outer lanes are [2,4], inner lanes [2]. The second result is [4,3].
    x = np.arange(24, dtype="float64").reshape(2, 3, 4)
    data = Tensor.from_numpy(x)
    program = make_ir(mapped, data)
    assert calls == [(2,)]
    y, s = program(data)
    np.testing.assert_allclose(y.numpy(), np.sin(x), rtol=1e-13)
    np.testing.assert_array_equal(s.numpy(), (x * x).sum(axis=0).T)
    assert calls == [(2,)]
    square = make_ir(vmap(vmap(Tensor.square)), data)
    np.testing.assert_array_equal(square(data).numpy(), x * x)


def test_structured_axes_shared_keywords_and_static_metadata():
    x = Tensor.from_numpy(np.arange(12, dtype="float64").reshape(4, 3))
    w = Tensor.from_numpy(np.array([2.0, 3.0, 4.0, 5.0]))
    bias = Tensor.from_numpy(np.array([-1.0, 0.0, 1.0, 2.0]))

    def lane(item, *, shift):
        values = item["x"] * item["w"] + shift
        return OrderedDict(
            [
                ("values", [values, values.sum()]),
                ("weight", item["w"]),
                ("name", item["name"]),
            ]
        )

    mapped = vmap(
        lane,
        ({"name": None, "w": None, "x": -1},),
        {"weight": None, "values": [1, 0], "name": None},
        strategy="program",
    )
    item = {"x": x, "w": w, "name": "linear"}

    def call(b):
        return mapped(item, shift=b)

    result = call(bias)
    assert isinstance(result, OrderedDict) and list(result) == [
        "values",
        "weight",
        "name",
    ]
    assert result["name"] == "linear"
    np.testing.assert_array_equal(result["weight"].numpy(), w.numpy())
    expected = x.numpy() * w.numpy()[:, None] + bias.numpy()[:, None]
    np.testing.assert_array_equal(result["values"][0].numpy(), expected)
    np.testing.assert_array_equal(result["values"][1].numpy(), expected.sum(axis=0))
    np.testing.assert_array_equal(
        grad(lambda b: call(b)["values"][1].sum())(bias).numpy(), np.full(4, 3.0)
    )

    # Keyword expressions from the outer trace are shared dynamic operands.
    traced = make_ir(
        lambda a, b: mapped({"x": a, "w": w, "name": "linear"}, shift=b), x, bias
    )
    np.testing.assert_array_equal(traced(x, bias)["values"][0].numpy(), expected)


def test_program_axes_follow_signature_order_and_registered_types():
    from rivet.autograd import register_pytree_node, unregister_pytree_node

    class Pair:
        def __init__(self, x, w, tag):
            self.x = x
            self.w = w
            self.tag = tag

    register_pytree_node(
        Pair, lambda p: ((p.x, p.w), p.tag), lambda tag, children: Pair(*children, tag)
    )
    try:
        spec = TensorSpec((2,))
        lane = make_ir(lambda p: Pair(p.x + p.w, p.w, p.tag), Pair(spec, spec, "v1"))
        x = Tensor.from_numpy(np.arange(6, dtype="float64").reshape(3, 2))
        weights = Tensor.from_numpy(np.array([2.0, 4.0]))
        result = vmap(lane, ((0, None),), (-1, None))(Pair(x, weights, "v1"))
        assert result.tag == "v1"
        np.testing.assert_array_equal(result.x.numpy(), (x.numpy() + weights.numpy()).T)
        np.testing.assert_array_equal(result.w.numpy(), weights.numpy())
    finally:
        unregister_pytree_node(Pair)

    # Dictionary insertion order at runtime may differ from the trace.
    lane = make_ir(lambda p: p["x"] * p["w"], {"x": spec, "w": spec})
    y = vmap(lane, ({"w": None, "x": 0},))({"w": weights, "x": x})
    np.testing.assert_array_equal(y.numpy(), x.numpy() * weights.numpy())


def test_per_sample_grad_and_grad_of_sum():
    calls = []

    def objective(x, w):
        calls.append(1)
        return (x * w).square().sum()

    x = Tensor.from_numpy(np.arange(12, dtype="float64").reshape(3, 4))
    w = Tensor.from_numpy(np.array([1.0, -2.0, 3.0, -4.0]))
    each = vmap(grad(objective, 1), (0, None), strategy="program")
    expected = 2 * x.numpy() ** 2 * w.numpy()
    np.testing.assert_array_equal(each(x, w).numpy(), expected)
    assert calls == [1]
    lane = make_ir(vmap(grad(objective, 1), (0, None)), x, w)
    np.testing.assert_array_equal(lane(x, w).numpy(), expected)
    assert len(calls) == 2
    total = make_ir(lambda a, b: vmap(objective, (0, None))(a, b).sum(), x, w).grad()
    _, dw = total(x, w)
    np.testing.assert_array_equal(dw.numpy(), expected.sum(axis=0))
    assert len(calls) == 3


def test_no_speculative_callback_execution_or_fallback():
    x = Tensor.ones((4, 3), dtype="float64")
    calls = []

    def lane(t):
        calls.append(type(t))
        return t.square()

    vmap(lane)(x)
    assert calls == [Tensor] * 4
    calls.clear()

    def fail(t):
        calls.append(type(t))
        raise LookupError("only one trace")

    with pytest.raises(LookupError, match="one trace"):
        vmap(fail, strategy="program")(x)
    assert calls == [Expr]
    calls.clear()
    vmap(lane)(x)
    assert calls == [Tensor] * 4
    with pytest.raises(TypeError, match="dynamic"):
        vmap(lambda t: t if t.sum() > 0 else -t, strategy="program")(x)


def test_axis_and_input_validation():
    x = Tensor.ones((3, 2), dtype="float64")
    with pytest.raises(ValueError, match="strategy"):
        vmap(Tensor.square, strategy="unknown")
    with pytest.raises(TypeError):
        vmap(Tensor.square, in_axes=True, strategy="program")
    with pytest.raises(TypeError):
        vmap(Tensor.square, out_axes=False, strategy="program")
    with pytest.raises(ValueError, match="same length"):
        vmap(lambda a, b: a + b, strategy="program")(x, x.t())
    with pytest.raises(ValueError, match="out_axes"):
        vmap(lambda a: {"a": a}, out_axes={"a": None}, strategy="program")(x)
    with pytest.raises(ValueError, match="in_axes"):
        vmap(lambda a: a["x"], in_axes=({"y": 0},), strategy="program")({"x": x})
    with pytest.raises(ValueError, match="mapped input"):
        vmap(Tensor.square, in_axes=None, strategy="program")(x)


def test_nested_program_strategy_does_not_retrace_per_outer_lane():
    calls = []

    def lane(t):
        calls.append(t.shape)
        return t.sum()

    x = np.arange(24, dtype="float64").reshape(2, 3, 4)
    tensor = Tensor.from_numpy(x)
    mapped = vmap(vmap(lane, strategy="program"))
    np.testing.assert_array_equal(mapped(tensor).numpy(), x.sum(axis=2))
    assert calls == [(4,)]
    program = make_ir(lane, TensorSpec((4,)))
    np.testing.assert_array_equal(vmap(vmap(program))(tensor).numpy(), x.sum(axis=2))
    assert len(calls) == 2


def test_static_output_prefix_does_not_consume_a_tensor_axis():
    x = Tensor.from_numpy(np.arange(6, dtype="float64").reshape(2, 3))
    fn = vmap(
        lambda t: ("tag", (t, t.square())), out_axes=(None, 0), strategy="program"
    )
    tag, (same, square) = fn(x)
    assert tag == "tag"
    np.testing.assert_array_equal(same.numpy(), x.numpy())
    np.testing.assert_array_equal(square.numpy(), x.numpy() ** 2)
