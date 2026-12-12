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


@pytest.mark.parametrize("f", [lambda t: t * t, lambda t: t + 1, lambda t: t.sin()])
def test_callable_requires_homogeneous_inputs(f):
    for point in [0.0, 1.0, -2.0]:
        with pytest.raises(AutogradError) as e:
            linear_transpose(f, Tensor(point))
        assert e.value.kind == "InvalidProgram"


@pytest.mark.parametrize("mode", ["pull", "push", "verified"])
@pytest.mark.parametrize("fail", [True, False])
def test_single_use_across_aliases(mode, fail):
    from rivet.autograd import linearize, vjp

    x = Tensor(3.0)
    if mode == "pull":
        _, h = vjp(Tensor.square, x)
    else:
        _, h = linearize(Tensor.square, x)
        if mode == "verified":
            h = h.verified()
    alias = h
    assert h.apply(Tensor(2.0)).item() == 12
    if fail:
        with pytest.raises(AutogradError) as e:
            alias.apply_once(Tensor([2.0]))
        assert e.value.kind == "SeedMismatch"
    else:
        assert alias.apply_once(Tensor(-1.0)).item() == -6
    for fn in (h, h.apply, alias.apply_once):
        with pytest.raises(AutogradError) as e:
            fn(Tensor(1.0))
        assert e.value.kind == "Consumed"


def test_pullback_consumption_even_on_structure_mismatch():
    from rivet.autograd import vjp

    _, pull = vjp(lambda a, b: {"z": a * b}, Tensor(2.0), Tensor(3.0))
    with pytest.raises(ValueError):
        pull.apply_once({})
    with pytest.raises(AutogradError) as e:
        pull({"z": Tensor(1.0)})
    assert e.value.kind == "Consumed"


def test_direction_cannot_be_disguised_as_a_constant():
    for fn in (lambda t: t * t.detach(), lambda t: t if t > 0 else -t):
        with pytest.raises(AutogradError) as exc:
            linear_transpose(fn, Tensor(1.0))
        assert exc.value.kind == "InvalidProgram"
