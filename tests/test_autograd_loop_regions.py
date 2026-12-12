import numpy as np
import pytest

from rivet import RandomKey, Tensor
from rivet.autograd import ProgramEffect, cond, fori_loop, make_ir, while_loop


def test_staged_for_reuses_dynamic_counts_and_validates_rewrites():
    one = Tensor(1.0)
    calls = []

    def body(i, x):
        calls.append(1)
        return 2 * x + i

    p = make_ir(lambda x, n: fori_loop(0, n, body, x, max_steps=3), one, one)
    assert calls == [1]
    for q in [p, p.optimized(), p.pruned()]:
        q.validate()
        assert any(e.op == "loop_guard" for e in q.effects)
        for n, y in enumerate([1, 2, 5, 12]):
            args = one, Tensor(float(n))
            result, push = q.linearize()(*args)
            assert result.item() == y
            assert push(one, one).item() == 2**n
            assert [v.item() for v in q.grad()(*args)] == [2**n, 0]
        for n in [4.0, 0.5, float("inf")]:
            with pytest.raises(ValueError, match="integer|max_steps"):
                q.grad()(one, Tensor(n))
    assert calls == [1]


def test_staged_while_lane_termination_and_empty_batch():
    def f(x):
        return while_loop(lambda a: a.lt_scalar(8), lambda a: 2 * a, x, max_steps=3)

    p = make_ir(f, Tensor(1.0))
    with pytest.raises(ValueError, match="max_steps"):
        p(Tensor(0.5))
    x = Tensor([1.0, 2.0, 4.0, 8.0])
    y, push = p.vmap(4).linearize()(x)
    np.testing.assert_array_equal(y.numpy(), [8] * 4)
    np.testing.assert_array_equal(push(x.ones_like()).numpy(), [8, 4, 2, 1])
    np.testing.assert_array_equal(
        push.transpose()(x.ones_like())[0].numpy(), [8, 4, 2, 1]
    )
    assert p.vmap(0)(Tensor.zeros((0,), dtype=x.dtype)).shape == (0,)


def test_nested_effects_preserve_stream_identity():
    key = RandomKey(143)
    p = make_ir(
        lambda x: cond(x, lambda v: v.random_uniform(key), lambda v: v, x),
        Tensor(1.0),
    )
    q = p.vmap(5, randomness="different").optimized()
    (effect,) = q.effects
    assert isinstance(effect, ProgramEffect)
    assert effect.op == "random_uniform" and effect.key == key
    assert effect.batch_rank == 1 and len(effect.path) == 3
    assert q.effects[0].path == effect.path
