"""Single-result eager choices and independent branch traces."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import Expr, TensorSpec, cond, grad, make_ir, switch


def test_eager_and_static_selectors_run_only_the_chosen_callback():
    def fail(_):
        raise AssertionError("dead branch ran")

    def square(x):
        return x.square()

    x = Tensor(3.0)
    assert cond(True, square, fail, x).item() == 9
    assert cond(False, fail, square, x).item() == 9
    assert cond(Tensor(-2.0), square, fail, x).item() == 9
    assert switch(-(10**100), [square, fail], x).item() == 9
    assert switch(10**100, (fail, square), x).item() == 9
    assert switch(Tensor(8, dtype="int64"), (fail, square), x).item() == 9
    assert grad(lambda a: cond(Tensor(0.0), fail, square, a))(x).item() == 6
    static = make_ir(lambda a: cond(0, fail, square, a), x)
    assert static(x).item() == 9
    assert static.grad()(x)[0].item() == 6


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_cond_traces_each_region_once_and_replays_only_the_selected_derivative(dtype):
    calls = []

    def yes(x, b):
        calls.append(("yes", type(x)))
        return x.square() + x * b

    def no(x, b):
        calls.append(("no", type(x)))
        return x - 2 * b

    def t(x):
        return Tensor(x, dtype=dtype)

    p = make_ir(lambda flag, x, b: cond(flag, yes, no, x, b), t(1), t(3), t(-1))
    assert calls == [("yes", Expr), ("no", Expr)]
    p.validate()
    pair = p.linearize()
    push, pull = p.jvp(), p.vjp()
    directions = t(100), t(2), t(-3)
    bound = []
    for flag, value, gx, gb in [(1, 6, 5, 3), (0, 5, 1, -2), (-1, 6, 5, 3)]:
        args = t(flag), t(3), t(-1)
        y, mapping = pair(*args)
        assert y.item() == p(*args).item() == p.optimized()(*args).item() == value
        expected = 2 * gx - 3 * gb
        assert (
            push(*args, *directions)[1].item()
            == mapping(*directions).item()
            == expected
        )
        for gradients, scale in [
            (pull(*args, t(2)), 2),
            (mapping.transpose()(t(2)), 2),
            (p.grad()(*args), 1),
        ]:
            dp, dx, db = gradients
            assert dp.item() == 0
            assert (dx.item(), db.item()) == (scale * gx, scale * gb)
        bound.append((mapping, expected))
    for mapping, expected in reversed(bound):
        assert mapping.transpose().transpose()(*directions).item() == expected
    assert calls == [("yes", Expr), ("no", Expr)]


def test_dynamic_switch_clips_integers_and_rejects_invalid_runtime_indices():
    branches = [lambda x: -x, lambda x: x.square(), lambda x: 3 * x]
    p = make_ir(lambda i, x: switch(i, branches, x), Tensor(1.0), Tensor(2.0))
    x = Tensor(2.0)
    for i, y, derivative in [
        (-3, -2, -1),
        (0, -2, -1),
        (1, 4, 4),
        (2, 6, 3),
        (7, 6, 3),
    ]:
        index = Tensor(float(i))
        assert p(index, x).item() == y
        assert [v.item() for v in p.grad()(index, x)] == [0, derivative]
    for bad in [0.5, float("inf"), float("nan")]:
        with pytest.raises(ValueError, match="integer"):
            p(Tensor(bad), x)
    assert p(Tensor(1.0), x).item() == 4


@pytest.mark.parametrize("size", [0, 1, 5])
def test_mapped_selectors_move_with_lanes_and_share_an_operand(size):
    spec = TensorSpec((2,))
    lane = make_ir(
        lambda i, x, b: cond(i, lambda a, c: a * c, lambda a, c: a + c, x, b),
        TensorSpec(()),
        spec,
        spec,
    )
    indices = (np.arange(size) % 2).astype("float64")
    values = np.arange(size * 2, dtype="float64").reshape(2, size)
    bias = np.array([4.0, -1.0])
    args = tuple(Tensor.from_numpy(a) for a in (indices, values, bias))
    p = lane.vmap(size, (0, -1, None), 1)
    result = p(*args)
    expected = np.where(indices, values * bias[:, None], values + bias[:, None])
    np.testing.assert_array_equal(result.numpy(), expected)
    loss = make_ir(lambda *xs: p(*xs).sum(), *args)
    di, dx, db = loss.grad()(*args)
    np.testing.assert_array_equal(di.numpy(), np.zeros_like(indices))
    np.testing.assert_array_equal(dx.numpy(), np.where(indices, bias[:, None], 1.0))
    np.testing.assert_array_equal(
        db.numpy(), np.where(indices, values, 1.0).sum(axis=1)
    )


def test_branch_signatures_callback_errors_and_lexical_capture():
    flag = Tensor(1.0)
    x = Tensor([1.0, 2.0])
    with pytest.raises(ValueError, match="branch"):
        make_ir(lambda p, a: cond(p, lambda v: v, lambda v: v.sum(), a), flag, x)
    with pytest.raises(TypeError):
        make_ir(lambda p, a: cond(p, lambda v: (v, v), lambda v: v, a), flag, x)
    with pytest.raises(ValueError, match="trace"):
        make_ir(lambda p, a: cond(p, lambda v: v + a, lambda v: v, a), flag, x)
    with pytest.raises(ValueError, match="scalar"):
        cond(x, lambda v: v, lambda v: -v, x)
    with pytest.raises(ValueError, match="branch"):
        switch(0, [], x)
    with pytest.raises(ValueError, match="operand"):
        cond(True, lambda: x, lambda: x)
    with pytest.raises(TypeError):
        switch(0, [None], x)

    def fail(_):
        raise LookupError("trace failure")

    with pytest.raises(LookupError, match="trace failure"):
        make_ir(lambda p, a: cond(p, lambda v: v, fail, a), flag, x)
    p = make_ir(lambda i, a: cond(i, lambda v: v, lambda v: -v, a), flag, x)
    np.testing.assert_array_equal(p(flag, x).numpy(), x.numpy())


@pytest.mark.parametrize("factor", [2.0, Tensor([2.0, 3.0])])
def test_mapped_selector_does_not_mask_shared_coefficients(factor):
    # The feature count deliberately equals the batch size. A rank check
    # alone cannot distinguish a shared coefficient from a lane value.
    lane = make_ir(
        lambda i, x: cond(i, lambda v: v * factor, lambda v: -v, x),
        TensorSpec(()),
        TensorSpec((2,)),
    )
    mapped = lane.vmap(2)
    pair = mapped.linearize()
    flags = Tensor([1.0, 0.0])
    x = Tensor([[1.0, 1.0], [1.0, 1.0]])
    first_row = [2, 3] if isinstance(factor, Tensor) else [2, 2]
    expected = np.array([first_row, [-1, -1]])
    y, mapping = pair(flags, x)
    for result in (y, mapped.jvp()(flags, x, flags, x)[1], mapping(flags, x)):
        np.testing.assert_array_equal(result.numpy(), expected)
    di, dx = mapping.transpose()(x)
    np.testing.assert_array_equal(di.numpy(), [0, 0])
    np.testing.assert_array_equal(dx.numpy(), expected)


def test_singular_dead_arm_does_not_contribute_a_coefficient():
    x = Tensor(0.0)
    flag = Tensor(1.0)
    p = make_ir(lambda i, v: cond(i, lambda a: -a, lambda a: a.log(), v), flag, x)
    value, linear = p.linearize()(flag, x)
    assert value.item() == 0
    assert linear(flag, flag).item() == -1
    assert linear.transpose()(flag)[1].item() == -1
    for residual in linear.residuals:
        assert np.isfinite(residual.numpy()).all()


def test_selector_dtype_is_independent_of_shared_operand_and_derivative_dtype():
    flag = Tensor(1.0, dtype="float64")
    x = Tensor(3.0, dtype="float32")
    one = Tensor(1.0, dtype="float32")
    p = make_ir(
        lambda i, a: cond(i, lambda t, s: t * s, lambda t, s: t - s, a, a), flag, x
    )
    pair = p.linearize()
    for selector, value, slope in [(flag, 9, 6), (Tensor(0.0), 0, 0)]:
        y, mapping = pair(selector, x)
        assert y.dtype == "float32" and y.item() == value
        assert mapping(selector, one).item() == slope
        for dp, dx in [p.grad()(selector, x), mapping.transpose()(one)]:
            assert dp.dtype == "float64" and dp.item() == 0
            assert dx.dtype == "float32" and dx.item() == slope


def test_branch_bodies_are_independently_validated_programs():
    x = Tensor(3.0)
    p = make_ir(lambda f, a: cond(f, lambda z: z.square(), lambda z: -z, a), x, x)
    op, _, _ = p.instructions[-1]
    assert op.name == "cond"
    assert [arm(x).item() for arm in op.branches] == [9, -3]
    for arm in op.branches:
        arm.validate()


def test_vmap_shared_switch_skips_nan_and_singular_derivative():
    t = Tensor(1.0)
    p = make_ir(lambda i, x: switch(i, [lambda a: -a, lambda a: a.log()], x), t, t)
    q = p.vmap(2, (None, 0))
    y, linear = q.linearize()(Tensor(0.0), Tensor([-1.0, 0.0]))
    np.testing.assert_array_equal(y.numpy(), [1, 0])
    np.testing.assert_array_equal(
        linear.transpose()(Tensor([1.0, 1.0]))[1].numpy(), [-1, -1]
    )
    assert all(np.isfinite(r.numpy()).all() for r in linear.residuals)


def test_vmap_selector_only_then_shared_over_an_outer_axis():
    t = Tensor(1.0)
    p = make_ir(lambda i, x: cond(i, lambda a: a.square(), lambda a: -a, x), t, t)
    q = p.vmap(2, (0, None)).vmap(3, (None, 0))
    y = q(Tensor([1.0, 0.0]), Tensor([1.0, 2.0, 3.0]))
    np.testing.assert_array_equal(y.numpy(), [[1, -1], [4, -2], [9, -3]])


@pytest.mark.parametrize("size", [0, 2])
def test_shared_selector_ignores_unused_mapped_operand(size):
    def square(x, y):
        return y.square()

    p = make_ir(
        lambda flag, x, y: cond(flag, square, square, x, y),
        *[TensorSpec(())] * 3,
    )
    shared = p.vmap(size, (None, 0, None), None)
    args = Tensor(1.0), Tensor.from_numpy(np.ones(size)), Tensor(3.0)
    assert shared(*args).item() == 9
    assert shared.grad()(*args)[2].item() == 6
    with pytest.raises(ValueError, match="unmapped"):
        p.vmap(size, (0, None, None), None)


def test_outer_map_preserves_inner_selector_axis():
    p = make_ir(
        lambda flag, x, y: cond(flag, lambda a, b: b.square(), lambda a, b: b, x, y),
        *[TensorSpec(())] * 3,
    )
    inner = p.vmap(2, (0, None, None), 0)
    outer = inner.vmap(3, (None, 0, None), None)
    args = Tensor([1.0, 0.0]), Tensor([1.0, 2.0, 3.0]), Tensor(4.0)
    np.testing.assert_array_equal(outer(*args).numpy(), [16, 4])
    loss = make_ir(lambda *xs: outer(*xs).sum(), *args)
    dx, dy = loss.grad()(*args)[1:]
    np.testing.assert_array_equal(dx.numpy(), [0, 0, 0])
    assert dy.item() == 9
