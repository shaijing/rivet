import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import (
    Expr,
    checkpoint,
    grad,
    hessian_expr,
    jit,
    jvp,
    linear_transpose,
    linearize,
    linearize_expr,
    make_ir,
    vjp,
)


def test_live_targets_keep_closure_constants_and_independent_alias_positions():
    saved = []

    def model(x, scale):
        u, v = x.reshape(()), x.reshape(())
        y = u.square() * v * scale
        push = linearize_expr(y, (u, v))
        saved.append(push)
        derivatives = push.transpose()(x)
        hess = hessian_expr(y, (u, v), max_bytes=32)
        return y, push((x, scale)), *derivatives, hess[0][1]

    p = make_ir(model, Tensor(2.0), Tensor(3.0))
    for f in (p, p.compile()):
        assert [x.item() for x in f(Tensor(2.0), Tensor(3.0))] == [24, 84, 48, 24, 12]
    with pytest.raises(ValueError, match="trace"):
        saved[0].transpose()
    with pytest.raises(ValueError, match="trace"):
        Expr.capture(Tensor(1.0))


def test_checkpoint_has_only_one_residual_and_replays_the_same_rule():
    calls = []

    def body(x):
        calls.append(1)
        return x.square().square()

    x = Tensor(2.0)
    p = make_ir(lambda z: checkpoint(body, z), x)
    assert [e.op for e in p.effects] == ["checkpoint"]
    y, push = p.linearize()(x)
    assert push.instructions == ["checkpoint"]
    assert [r.item() for r in push.residuals] == [2.0]
    assert y.item() == 16 and push(Tensor(3.0)).item() == 96
    assert push.transpose()(Tensor(5.0))[0].item() == 160
    assert grad(grad(p.compile()))(x).item() == 48
    assert calls == [1]
    batched = p.vmap(3).compile()
    np.testing.assert_array_equal(
        batched(Tensor([2.0, 3.0, 4.0])).numpy(), [16.0, 81.0, 256.0]
    )


def test_reusable_jitted_maps_differentiate_directions_and_seeds():
    def f(x):
        return x**3

    def outputs(x, v, s):
        _, push = linearize(f, x)
        _, pull = vjp(f, x)
        return push(v), linear_transpose(push)(s)[0], pull(s), jvp(f, x, v)[1]

    p = jit(outputs)
    args = Tensor(2.0), Tensor(3.0), Tensor(5.0)
    assert [t.item() for t in p(*args)] == [36, 60, 60, 36]
    grads = grad(lambda x, v, s: sum(outputs(x, v, s)), argnums=(0, 1, 2))
    assert [t.item() for t in jit(grads)(*args)] == [192, 24, 24]


def test_callable_transpose_and_symbolic_hvp_inside_jit():
    from rivet.autograd import AutogradError, hvp

    x = Tensor(2.0)
    assert jit(lambda t: linear_transpose(lambda v: v * t, t)(t)[0])(x).item() == 4
    assert jit(lambda t: hvp(lambda v: v**3, t, t))(x).item() == 24
    with pytest.raises(AutogradError, match="homogeneous"):
        jit(lambda t: linear_transpose(lambda v: v * v, t)(t)[0])(x)
