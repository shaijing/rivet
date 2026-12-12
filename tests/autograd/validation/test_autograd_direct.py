"""Shared CPU F64 contract for direct linearization and transposition."""

import json
from pathlib import Path

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import (
    AutogradError,
    grad,
    jvp,
    linearize,
    make_ir,
    value_and_grad,
    vjp,
)

CASE = json.loads(
    (
        Path(__file__).resolve().parents[3]
        / "crates/rivet-core/tests/fixtures/direct_ad.json"
    ).read_text()
)


def tensor(name):
    return Tensor(CASE[name], dtype=CASE["dtype"])


def array(x):
    assert x.dtype == CASE["dtype"] and x.device == CASE["device"]
    return x.numpy()


def loss(x, b, unused):
    z = x + b
    return (z * z).sum()


def test_independent_oracle():
    x, b, dx, db = (np.array(CASE[k], dtype=np.float64) for k in ("x", "b", "dx", "db"))
    z = x + b
    dz = dx + db
    np.testing.assert_array_equal(z, CASE["z"])
    np.testing.assert_array_equal(dz, CASE["dz"])
    assert (z * z).sum() == CASE["y"]
    assert (2 * z * dz).sum() == CASE["dy"]
    cx = 4 * z
    np.testing.assert_array_equal(cx, CASE["cx"])
    np.testing.assert_array_equal(cx.sum(0), CASE["cb"])
    assert 2 * CASE["dy"] == CASE["inner"] == (dx * cx).sum() + db @ cx.sum(0)


def test_eager_functions_preserve_slots_and_point():
    x, b, u = (tensor(k).require_grad() for k in ("x", "b", "unused"))
    args = (x, b, u)
    for p in args:
        p.sum().backward()
    directions = (tensor("dx"), tensor("db"), u.detach())
    saved = [array(p.grad).copy() for p in args]
    calls = []

    def counted(*params):
        calls.append(1)
        return loss(*params)

    y, push = linearize(counted, *args)
    assert y.item() == CASE["y"]
    for _ in range(2):
        assert push(*directions).item() == CASE["dy"]
    assert len(calls) == 1
    assert jvp(loss, args, directions)[1].item() == CASE["dy"]
    y, pull = vjp(counted, *args)
    assert y.item() == CASE["y"]
    with pytest.raises(AutogradError) as e:
        pull(tensor("bad_seed"))
    assert e.value.kind == "SeedMismatch"
    for seed in CASE["seeds"]:
        gx, gb, gu = pull(Tensor(float(seed), dtype=CASE["dtype"]))
        np.testing.assert_array_equal(array(gx), np.array(CASE["cx"]) * seed / 2)
        np.testing.assert_array_equal(array(gb), np.array(CASE["cb"]) * seed / 2)
        np.testing.assert_array_equal(array(gu), np.zeros(3))
    assert len(calls) == 2
    y2, pull2 = vjp(loss, x, tensor("other_b"), u)
    assert y2.item() == CASE["other_y"]
    np.testing.assert_array_equal(array(pull2(Tensor(2.0))[1]), CASE["other_cb"])
    np.testing.assert_array_equal(array(pull(Tensor(2.0))[1]), CASE["cb"])
    y, g = value_and_grad(loss, (0, 1, 2))(*args)
    assert y.item() == CASE["y"]
    for actual, again in zip(g, grad(loss, (0, 1, 2))(*args), strict=True):
        np.testing.assert_array_equal(array(actual), array(again))
    np.testing.assert_array_equal(array(g[0]), np.array(CASE["cx"]) / 2)
    np.testing.assert_array_equal(array(g[1]), np.array(CASE["cb"]) / 2)
    np.testing.assert_array_equal(array(g[2]), np.zeros(3))
    for p, old in zip(args, saved, strict=True):
        np.testing.assert_array_equal(array(p.grad), old)
    da, db = grad(lambda a, b: (a * b).sum(), (0, 1))(x, x)
    for part in (da, db):
        np.testing.assert_array_equal(array(part), CASE["x"])


def test_general_ssa_and_leaf_training():
    x, b, u = map(tensor, ("x", "b", "unused"))
    p = make_ir(loss, x, b, u)
    assert p(x, b, u).item() == CASE["y"]
    assert p.jvp()(x, b, u, tensor("dx"), tensor("db"), u)[1].item() == CASE["dy"]
    gx, gb, gu = p.vjp()(x, b, u, Tensor(2.0))
    for got, expected in [(gx, CASE["cx"]), (gb, CASE["cb"]), (gu, [0, 0, 0])]:
        np.testing.assert_array_equal(array(got), expected)
    x, b = x.require_grad(), b.require_grad()
    for n in (1, 2):
        y = loss(x, b, u)
        with pytest.raises(AutogradError) as e:
            y.backward(tensor("bad_seed"))
        assert e.value.kind == "SeedMismatch"
        for t, key in ((x, "cx"), (b, "cb")):
            if n == 1:
                assert t.grad is None
            else:
                np.testing.assert_array_equal(array(t.grad), np.array(CASE[key]) / 2)
        y.backward()
        for t, key in ((x, "cx"), (b, "cb")):
            np.testing.assert_array_equal(array(t.grad), np.array(CASE[key]) * n / 2)
    snapshot = x.grad
    x.zero_grad()
    b.zero_grad()
    assert x.grad is b.grad is None
    np.testing.assert_array_equal(array(snapshot), CASE["cx"])


def test_two_entry_points_share_one_coefficient_and_signature():
    from rivet.autograd import TensorSpec, linear_transpose

    x, b, u = map(tensor, ("x", "b", "unused"))
    directions = tensor("dx"), tensor("db"), u
    y, push = linearize(loss, x, b, u)
    eager = push.verified()
    pair = make_ir(loss, x, b, u).linearize()
    raw, residuals = pair.primal(x, b, u)
    yy, staged = pair(x, b, u)
    assert raw.item() == y.item() == yy.item() == CASE["y"]
    assert len(residuals) == 1
    np.testing.assert_array_equal(array(residuals[0]), CASE["z"])
    assert (
        pair.instructions
        == eager.instructions
        == staged.instructions
        == ["broadcast", "add", "scale", "scale", "add", "sum"]
    )
    assert (
        pair.residual_specs
        == eager.residual_specs
        == staged.residual_specs
        == [TensorSpec.of(x)]
    )
    assert pair.residual_uses == eager.residual_uses == staged.residual_uses == [[2, 3]]
    for handle in (eager, staged):
        np.testing.assert_array_equal(array(handle.residuals[0]), CASE["z"])
        t = linear_transpose(handle)
        double = linear_transpose(t)
        for seed in CASE["seeds"]:
            g = t.apply(Tensor(float(seed)))
            for actual, expected in zip(
                g,
                (
                    np.array(CASE["cx"]) * seed / 2,
                    np.array(CASE["cb"]) * seed / 2,
                    [0, 0, 0],
                ),
                strict=True,
            ):
                np.testing.assert_array_equal(array(actual), expected)
            rhs = sum((a * d).sum().item() for a, d in zip(g, directions, strict=True))
            assert seed * handle(*directions).item() == rhs == seed * CASE["inner"] / 2
        assert double(*directions).item() == CASE["dy"]
    _, other = pair(x, tensor("other_b"), u)
    for current, expected in [(staged, "dy"), (other, "other_dy"), (staged, "dy")]:
        assert current(*directions).item() == CASE[expected]
    np.testing.assert_array_equal(
        array(linear_transpose(push).apply(Tensor(2.0))[1]), CASE["cb"]
    )


def test_residual_path_and_seed_remain_visible_to_outer_trace():
    from rivet.autograd import linear_transpose

    x = Tensor(2.0)

    def cube(t):
        return t * t * t

    pair = make_ir(cube, x).linearize()
    for source in [lambda t: linearize(cube, t)[1].verified(), lambda t: pair(t)[1]]:

        def contract(t, w, source=source):
            return linear_transpose(source(t))(w)[0]

        dx, dw = grad(contract, (0, 1))(x, Tensor(5.0))
        assert dx.item() == 60 and dw.item() == 12


def test_stopped_and_dead_results_do_not_retain_coefficients():
    def f(x):
        _dead = x.square()
        return x + x.square().detach()

    p = make_ir(f, Tensor(3.0)).linearize()
    y, handle = p(Tensor(3.0))
    assert p.residual_specs == handle.residuals == []
    assert y.item() == 12 and handle(Tensor(2.0)).item() == 2
