"""Nested portable programs and transactional loop-carried state."""

import numpy as np
import pytest

from rivet import RandomKey, Tensor
from rivet.autograd import checkpoint, cond, make_ir, while_loop


def scalar(x):
    return Tensor(x, dtype="float64")


def test_loop_state_commit_and_rollback():
    def update(x, state):
        y = while_loop(lambda t: t.lt_scalar(8), lambda t: 2 * t, x, max_steps=3)
        return y, {"total": state["total"] + y, "last": x}

    initial = {"total": scalar(0), "last": scalar(0)}
    p = make_ir(update, scalar(1), initial)
    frozen = p.freeze(cse=True)
    assert "rivet.loop_guard" in p.pliron_ir()
    run = frozen.with_state(initial)
    assert run(scalar(1)).item() == 8
    with pytest.raises(ValueError):
        run(scalar(0))
    assert run.state["total"].item() == 8
    assert run.state["last"].item() == 1
    assert run(scalar(5)).item() == 10
    assert run.state["total"].item() == 18
    assert frozen.with_state(initial).state["total"].item() == 0


def test_random_remat_replay_and_nested_mapping():
    def f(x):
        return checkpoint(lambda t: t * t.random_uniform(RandomKey(42)), x)

    p = make_ir(f, scalar(2))
    assert "rivet.checkpoint" in p.pliron_ir()
    q = p.vmap(4, randomness="different").vmap(2, randomness="same")
    frozen = q.freeze(cse=True)
    assert [e.path for e in frozen.effects] == [e.path for e in q.effects]
    x = Tensor.ones((2, 4), dtype="float64")
    y = frozen(x).numpy()
    np.testing.assert_array_equal(y[0], y[1])
    assert len(set(y[0])) == 4
    pair = q.linearize_ir()
    np.testing.assert_array_equal(pair.vjp((x,), x)[0].numpy(), y)
    np.testing.assert_array_equal(pair.jvp((x,), (x,))[1].numpy(), y)
    np.testing.assert_array_equal(
        p.grad().vmap(4, randomness="different").freeze()(x[0])[0].numpy(), y[0]
    )


def test_custom_regions_and_higher_order():
    x = scalar(3)
    p = make_ir(lambda t: t.square(), x)
    r = make_ir(lambda t, d: 3 * t * d, x, x)
    for q in (p.custom_jvp(r), p.custom_vjp(r, supports_higher_order=True)):
        assert "rivet.custom_" in q.pliron_ir()
        assert q.freeze()(x).item() == 9
        assert q.linearize_ir().grad(x)[0].item() == 9
        assert q.grad().vjp().freeze()(x, (scalar(1),))[0].item() == 3


def test_shared_region_random_policy():
    def f(x, shared):
        return x + cond(
            shared, lambda t: t.random_normal(RandomKey(3)), lambda t: t, shared
        )

    p = make_ir(f, scalar(0), scalar(1))
    with pytest.raises(ValueError, match="random"):
        p.vmap(4, (0, None))
    x = Tensor.zeros((4,), dtype="float64")
    for policy, count in (("same", 1), ("different", 4)):
        mapped = p.vmap(4, (0, None), randomness=policy)
        assert len(set(mapped.freeze()(x, scalar(1)).numpy())) == count


def test_first_order_barrier_and_loop_batch_transpose():
    from rivet.autograd import AutogradError

    x = scalar(2)
    p = make_ir(lambda t: t.square(), x)
    custom = p.custom_vjp(make_ir(lambda t, d: 3 * t * d, x, x))
    assert custom.grad().freeze(cse=True)(x)[0].item() == 6
    with pytest.raises(AutogradError, match="HigherOrderUnsupported"):
        custom.linearize_ir()

    def double(t):
        return while_loop(lambda a: a.lt_scalar(8), lambda a: 2 * a, t, max_steps=3)

    p = make_ir(double, x)
    batch = Tensor([1, 2, 4, 8], dtype="float64")
    seed = batch.ones_like()
    pair = p.vmap(4).linearize_ir()
    dx = pair.vjp((batch,), seed)[0]
    np.testing.assert_array_equal(dx.numpy(), [8, 4, 2, 1])
    np.testing.assert_array_equal(
        p.grad().vmap(4).freeze()(batch)[0].numpy(), dx.numpy()
    )
    with pytest.raises(ValueError, match="max_steps"):
        pair.jvp((batch.zeros_like(),), (seed,))


def test_state_signature_and_effect_order():
    a = scalar(1)
    p = make_ir(lambda x, s: (x, [s]), a, a)
    with pytest.raises((ValueError, TypeError)):
        p.freeze().with_state(a)
    p = make_ir(lambda x, s: (x, s), a, a)
    with pytest.raises(ValueError):
        p.freeze().with_state(Tensor.ones((1,), dtype="float64"))

    def draws(x):
        x.random_uniform(RandomKey(3))
        x.random_uniform(RandomKey(3))
        return x

    p = make_ir(draws, a)
    assert len(p.optimized().freeze(cse=True).effects) == 2


def test_vmap_shared_cond_skips_loop_and_commits_only_selected_state():
    def update(pred, x, state):
        y = cond(
            pred,
            lambda t: t.square(),
            lambda t: while_loop(
                lambda z: z.lt_scalar(8), lambda z: z * 2, t, max_steps=1
            ),
            x,
        )
        return y, state + y

    p = make_ir(update, scalar(1), scalar(1), scalar(0)).vmap(2, (None, 0, 0))
    x = scalar([1, 2])
    initial = scalar([0, 0])
    np.testing.assert_array_equal(p(scalar(1), x, initial)[0].numpy(), [1, 4])
    run = p.freeze(cse=True).with_state(initial)
    np.testing.assert_array_equal(run(scalar(1), x).numpy(), [1, 4])
    with pytest.raises(ValueError, match="max_steps"):
        run(scalar(0), x)
    np.testing.assert_array_equal(run.state.numpy(), [1, 4])


def test_vmap_shared_selector_random_policy_and_nested_cond():
    def f(flag, inner, x):
        return cond(
            flag,
            lambda i, t: cond(i, lambda a: a.square(), lambda a: -a, t),
            lambda i, t: t.random_uniform(RandomKey(42)),
            inner,
            x,
        )

    p = make_ir(f, scalar(1), scalar(1), scalar(1))
    axes = (None, None, 0)
    with pytest.raises(ValueError, match="random"):
        p.vmap(4, axes)
    for policy, unique in [("same", 1), ("different", 4)]:
        q = p.vmap(4, axes, randomness=policy)
        x = scalar([1, 2, 3, 4])
        np.testing.assert_array_equal(q(scalar(1), scalar(1), x).numpy(), [1, 4, 9, 16])
        assert len(set(q(scalar(0), scalar(1), x).numpy())) == unique
