"""Checked direction-only programs and residual binding."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import AutogradError, TensorSpec, linear_transpose, make_ir


@pytest.mark.parametrize(
    "f", [lambda v: v * v, lambda v: v + 1.0, lambda v: v.exp(), lambda v: v.detach()]
)
def test_reject_unverified_and_affine(f):
    p = make_ir(f, TensorSpec((2,)))
    p.validate()
    with pytest.raises(AutogradError) as exc:
        p.verify_linear()
    assert exc.value.kind == "InvalidProgram" and "instruction" in exc.value.reason


def test_cross_arena_and_invalid_broadcast():
    spec = TensorSpec((2, 3))
    with pytest.raises(ValueError):
        make_ir(lambda v: v.broadcast_as((4, 3)), spec)

    def outer(v):
        with pytest.raises(ValueError, match="different trace"):
            make_ir(lambda t: t + v, spec)
        return v

    make_ir(outer, spec)


def test_checked_map_signature_double_transpose_and_consumption():
    def model(x, b, unused):
        z = 2 * (x + b)
        a = z.sum()
        return a, a

    p = make_ir(model, TensorSpec((2, 2)), TensorSpec((2,)), TensorSpec((3,)))
    linear = p.verify_linear()
    assert linear.instructions == ["broadcast", "add", "scale", "sum"]
    assert linear.residual_uses == [[2]]
    assert linear.residual_specs == [TensorSpec(())]
    assert linear.residuals[0].item() == 2.0
    for bad in [[], [Tensor([2.0])], [Tensor(2.0, dtype="float32")]]:
        with pytest.raises(AutogradError) as e:
            linear.bind(bad)
        assert e.value.kind == "ResidualMismatch"
    t = linear_transpose(linear)
    g = t.apply((Tensor(3.0), Tensor(-1.0)))
    for actual, expected in zip(
        g, [np.full((2, 2), 4.0), np.full(2, 8.0), np.zeros(3)], strict=True
    ):
        np.testing.assert_array_equal(actual.numpy(), expected)
    args = (Tensor.from_numpy(np.eye(2)), Tensor([1.0, 0.0]), g[2])
    for m in (linear, linear_transpose(t)):
        assert [y.item() for y in m(*args)] == [8.0, 8.0]
    assert linear.bind([Tensor(-1.0)])(*args)[0].item() == -4.0
    alias = t
    with pytest.raises(AutogradError) as exc:
        t.apply_once((Tensor([1.0]), Tensor(1.0)))
    assert exc.value.kind == "SeedMismatch"
    with pytest.raises(AutogradError) as exc:
        alias((Tensor(1.0), Tensor(2.0)))
    assert exc.value.kind == "Consumed"
    assert linear(*args)[0].item() == 8.0
