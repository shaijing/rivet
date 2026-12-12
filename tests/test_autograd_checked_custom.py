"""Custom derivative callbacks are checked before automatic transposition."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import (
    AutogradError,
    Tangent,
    custom_jvp,
    custom_vjp,
    grad,
    jvp,
    linearize_symbolic,
    vjp,
)


def polynomial(d):
    # Agrees with the identity at zero, to first order at zero, and on
    # both scalar consistency probes (+/- 11/16).
    q = d.square()
    return d + q * (q - 121 / 256)


@pytest.mark.parametrize(
    "bad",
    [
        polynomial,
        lambda d: d.detach(),
        lambda d: d * d.detach(),
        lambda d: d.affine(2.0, 1.0),
        lambda d: d.reshape((1,)),
    ],
)
def test_both_automatic_transposes_reject_invalid_rules(bad):
    @custom_jvp
    def forward(t):
        return t

    @forward.defjvp
    def tangent(xs, ds):
        return xs[0], bad(ds[0])

    @custom_vjp
    def reverse(t):
        return t

    reverse.defvjp(
        lambda t: (t, None), lambda _, g: (bad(g),), supports_higher_order=True
    )
    x = Tensor(2.0)
    for op, evaluate in [
        ("custom_jvp", lambda: grad(forward)(x)),
        ("custom_vjp", lambda: jvp(reverse, x, x)),
    ]:
        with pytest.raises(AutogradError) as caught:
            evaluate()
        assert caught.value.kind == "SeedMismatch" and caught.value.op == op
        assert grad(Tensor.square)(x).item() == 4


def select(ids, x):
    return x.index_select(ids, 0).square()


def select_rule(reverse):
    if reverse:
        f = custom_vjp(select)

        def backward(saved, seed):
            ids, (x,) = saved["operands"]
            weights = x.zeros_like().index_add(ids, seed, 0)
            return None, 2 * x * weights

        f.defvjp(
            lambda ids, x: (select(ids, x), {"operands": (ids, [x])}),
            backward,
            supports_higher_order=True,
        )
    else:
        f = custom_jvp(select)

        @f.defjvp
        def tangent(primals, directions):
            ids, x = primals
            di, dx = directions
            assert di is None
            return select(ids, x), (2 * x * dx).index_select(ids, 0)

    return f


@pytest.mark.parametrize("reverse", [False, True])
def test_integer_slots_symbolic_zeros_and_mixed_derivatives(reverse):
    op = select_rule(reverse)
    ids = Tensor([1, 1, 0], dtype="int64")
    x, v, seed = Tensor([2.0, 3.0]), Tensor([1.0, -2.0]), Tensor([3.0, -1.0, 3.0])

    def f(t):
        return op(ids, t)

    dy = jvp(f, x, v)[1]
    dx = vjp(f, x)[1](seed)
    np.testing.assert_array_equal(dy.numpy(), [-12, -12, 4])
    np.testing.assert_array_equal(dx.numpy(), [12, 12])
    assert (dy * seed).sum().item() == (dx * v).sum().item() == -12
    _, push = linearize_symbolic(op, ids, x)
    assert push(Tangent.NoTangent, Tangent.Zero) is Tangent.Zero
    di, dx = push.transpose(seed)
    assert di is Tangent.NoTangent
    np.testing.assert_array_equal(dx.numpy(), [12, 12])
    df = grad(lambda t: f(t).sum())
    np.testing.assert_array_equal(grad(lambda t: df(t).sum())(x).numpy(), [2, 4])
    np.testing.assert_array_equal(jvp(df, x, v)[1].numpy(), [2, -8])


def test_nondifferentiable_input_rejects_cotangents_and_missing_rules():
    op = custom_vjp(select)
    ids = Tensor([1, 1, 0], dtype="int64")
    x = Tensor([2.0, 3.0])

    def objective(t):
        return op(ids, t).sum()

    with pytest.raises(ValueError, match="register"):
        grad(objective)(x)
    op.defvjp(lambda i, t: (select(i, t), i), lambda i, g: (i, None))
    with pytest.raises(AutogradError, match="no tangent space"):
        grad(objective)(x)
    with pytest.raises(AutogradError) as error:
        jvp(objective, x, x)
    assert error.value.kind == "HigherOrderUnsupported"


@pytest.mark.parametrize("reverse", [False, True])
def test_captured_coefficient_at_constant_inner_point(reverse):
    x = Tensor(2.0)
    c = Tensor(3.0)

    def slope(coefficient):
        if reverse:
            f = custom_vjp(Tensor.square)
            f.defvjp(
                lambda t: (t.square(), {"x": t, "factor": coefficient.square()}),
                lambda saved, seed: saved["x"] * saved["factor"] * seed,
                supports_higher_order=True,
            )
        else:
            f = custom_jvp(Tensor.square)

            @f.defjvp
            def tangent(xs, ds):
                return xs[0].square(), xs[0] * coefficient.square() * ds[0]

        return grad(f)(x)

    assert slope(c).item() == 18
    assert grad(slope)(c).item() == 12
    assert jvp(slope, c, x)[1].item() == 24
    assert grad(grad(slope))(c).item() == 4
