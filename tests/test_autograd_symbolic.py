"""Tangent space, connectivity and zero sensitivity are separate properties."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import (
    AutogradError,
    SymbolicLinearization,
    Tangent,
    checkpoint,
    custom_jvp,
    grad,
    jvp_symbolic,
    linearize_symbolic,
    parallel_backward,
)


def scalar(value):
    return Tensor(value, dtype="float64")


def test_integer_indices_and_outputs_have_no_tangent():
    x = Tensor([2.0, 4.0, 5.0], dtype="float64")
    ids = Tensor([2, 0, 2], dtype="int64")

    def select(t, i):
        return {"values": t.index_select(i, 0), "index": i, "label": "repeated"}

    y, dy = jvp_symbolic(select, (x, ids), (x, Tangent.NoTangent))
    np.testing.assert_array_equal(y["values"].numpy(), [5.0, 2.0, 5.0])
    np.testing.assert_array_equal(dy["values"].numpy(), y["values"].numpy())
    assert y["label"] == "repeated" and y["index"].dtype == ids.dtype
    assert dy["index"] is Tangent.NoTangent and dy["label"] is None
    _, linear = linearize_symbolic(select, x, ids)
    assert isinstance(linear, SymbolicLinearization)
    dx, di = linear.transpose({"index": Tangent.NoTangent, "label": None, "values": x})
    np.testing.assert_array_equal(dx.numpy(), [4.0, 0.0, 7.0])
    assert di is Tangent.NoTangent
    assert dx.device == dy["values"].device == x.device == "cpu"


def test_symbolic_zero_bypasses_custom_rule_and_preserves_concrete_zero():
    calls = []

    @custom_jvp
    def square(x):
        return x.square()

    @square.defjvp
    def tangent(primals, directions):
        calls.append(1)
        return square(*primals), 2 * primals[0] * directions[0]

    x = scalar(3)
    y, linear = linearize_symbolic(square, x)
    assert y.item() == 9
    # Rust checks the user rule at zero and two opposite probes during tracing.
    assert len(calls) == 3
    assert linear(Tangent.Zero) is Tangent.Zero
    assert linear(Tangent.Unused) is Tangent.Zero
    assert linear.transpose(Tangent.Zero) == (Tangent.Zero,)
    assert len(calls) == 3
    assert linear(scalar(0)).item() == 0
    assert linear(x).item() == 18
    assert len(calls) == 5


def test_disconnected_aliases_repeated_outputs_and_static_tree_slots():
    x = scalar(3)
    p = OrderedDict(weights=[x, x], config=("shared", True), empty={})
    seen = []

    def fn(params, offset):
        seen.append(1)
        z = params["weights"][0] * offset
        return (z, [z, z.detach()], 7)

    _, linear = linearize_symbolic(fn, p, x)
    slots = OrderedDict(empty={}, config=(None, None), weights=[Tangent.Zero, x])
    first, (second, constant), static = linear(slots, scalar(2))
    assert first.item() == second.item() == 6
    assert constant is Tangent.Zero and static is None
    dp, db = linear.transpose((scalar(2), [scalar(1), scalar(9)], None))
    assert type(dp) is OrderedDict and list(dp) == list(p)
    assert dp["weights"][0].item() == db.item() == 9
    assert dp["weights"][1] is Tangent.Unused
    assert dp["config"] == (None, None) and dp["empty"] == {}
    with ThreadPoolExecutor(4) as pool:
        values = pool.map(lambda i: linear(slots, scalar(i))[0].item(), range(8))
        assert list(values) == [3 * i for i in range(8)]
    assert seen == [1]


def test_single_primal_and_outer_dependencies():
    x = scalar(2)
    assert jvp_symbolic(Tensor.square, x, Tangent.Zero)[1] is Tangent.Zero
    assert jvp_symbolic(Tensor.square, x, x)[1].item() == 8
    assert grad(lambda t: jvp_symbolic(Tensor.square, t, t)[1])(x).item() == 8

    def weighted(t):
        _, linear = linearize_symbolic(Tensor.square, t)
        return linear.transpose(t)[0]

    assert grad(weighted)(x).item() == 8


def test_reject_mismatched_seeds_then_reuse():
    x = scalar(3)
    i = Tensor(1, dtype="int32")
    _, linear = linearize_symbolic(lambda a, b: (a, b), x, i)
    for invalid in (
        (Tangent.NoTangent, Tangent.NoTangent),
        (Tangent.Zero, Tangent.Zero),
        (Tangent.Zero, i),
        (Tensor.ones((1,), dtype=x.dtype), Tangent.NoTangent),
        (Tensor(1.0, dtype="float32"), Tangent.NoTangent),
    ):
        with pytest.raises(AutogradError):
            linear(*invalid)
        with pytest.raises(AutogradError):
            linear.transpose(invalid)
    with pytest.raises(TypeError):
        linear(None, Tangent.NoTangent)
    with pytest.raises(ValueError):
        linear(Tangent.Zero)
    with pytest.raises(TypeError):
        linear.transpose([x, Tangent.NoTangent])
    # This build can only construct CPU tensors. A foreign seed cannot
    # be created by requesting an unregistered device.
    with pytest.raises(ValueError, match="device"):
        x.copy_to("cuda")
    dx, di = linear(x.copy_to("cpu"), Tangent.NoTangent)
    assert dx.item() == 3 and di is Tangent.NoTangent


def test_integer_only_inputs_and_symbolic_broadcast_views():
    index = Tensor(2, dtype="int32")
    _, linear = linearize_symbolic(lambda i: (i, scalar(1)), index)
    assert linear(Tangent.NoTangent) == (Tangent.NoTangent, Tangent.Zero)
    assert linear.transpose((Tangent.NoTangent, scalar(5))) == (Tangent.NoTangent,)

    x = scalar(1).broadcast_to((1 << 34,))
    _, linear = linearize_symbolic(lambda a, b: (a, b.detach()), x, x)
    zeros = Tangent.Zero, Tangent.Zero
    assert linear(*zeros) == zeros
    assert linear.transpose(zeros) == (Tangent.Zero, Tangent.Unused)


def test_zero_branch_skips_checkpoint_replay_with_live_siblings():
    calls = []

    def square(t):
        calls.append(1)
        return t.square()

    def function(a, b, unused):
        z = b.square()
        return checkpoint(square, a), z, z

    x = scalar(2)
    _, linear = linearize_symbolic(function, x, x, x)
    assert calls == [1]
    a, b, c = linear(Tangent.Zero, x, Tangent.Unused)
    assert a is Tangent.Zero and b.item() == c.item() == 8
    with parallel_backward(2):
        a, b, c = linear.transpose((Tangent.Zero, x, x))
    assert a is Tangent.Zero and b.item() == 16 and c is Tangent.Unused
    assert calls == [1]
    a, b, c = linear.transpose((x, Tangent.Zero, Tangent.Zero))
    assert a.item() == 8 and b is Tangent.Zero and c is Tangent.Unused
    assert calls == [1, 1]
