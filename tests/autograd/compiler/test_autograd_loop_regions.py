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


def test_while_size_and_unbounded_tape():
    x = Tensor(2.0)
    sizes = []
    for limit in (2, 64, 1_000_000, None):
        p = make_ir(
            lambda t: while_loop(
                lambda a: a.lt_scalar(10), lambda a: a.square(), t, max_steps=limit
            ),
            x,
        )
        assert p.pliron_ir().count("rivet.while") == 1
        assert "rivet.cond" not in p.pliron_ir()
        sizes.append((p.instruction_count, p.grad().instruction_count))
        assert p.grad().freeze()(x)[0].item() == 32
    assert len(set(sizes)) == 1
    assert while_loop(lambda t: t.item() < 10, lambda t: t.square(), x).item() == 16


def test_shared_scan_region_and_reverse_capture_gradients():
    from rivet.autograd import scan

    def loss(c, xs, w):
        def body(a, x):
            y = a + w * x
            return y, y.square()

        carry, ys = scan(body, c, xs, reverse=True)
        return carry + ys.sum()

    args = Tensor(1.0), Tensor([1.0, 2.0, 3.0]), Tensor(2.0)
    p = make_ir(loss, *args)
    assert p.pliron_ir().count("rivet.scan") == 1
    assert p.pliron_ir().count("rivet.yield") == 1
    assert p.freeze(cse=True)(*args).item() == 13 + 13**2 + 11**2 + 7**2
    dc, dx, dw = p.grad().freeze(cse=True)(*args)
    assert dc.item() == 63
    np.testing.assert_array_equal(dx.numpy(), [54, 98, 126])
    assert dw.item() == 27 + 49 * 2 + 63 * 3


def test_static_and_dynamic_for_size():
    x = Tensor(1.0)
    for n in (1, 1024):
        p = make_ir(lambda a: fori_loop(0, n, lambda i, c: c + i, a), x)
        assert p.pliron_ir().count("rivet.for") == 1
        assert p.instruction_count == 2
        assert p.grad()(x)[0].item() == 1
        q = make_ir(
            lambda a, b: fori_loop(0, b, lambda i, c: c + i, a, max_steps=n), x, x
        )
        assert q.pliron_ir().count("rivet.for") == 1
        assert q.instruction_count == 2


def test_scan_length_does_not_change_primal_or_transpose_size():
    from rivet.autograd import scan

    def f(c, xs):
        return scan(lambda a, x: (a + x, a * x), c, xs)

    sizes = []
    for length in (1, 1024):
        args = Tensor(1.0), Tensor.ones((length,), dtype="float64")
        p = make_ir(f, *args)
        sizes.append((p.instruction_count, p.vjp().instruction_count))
        assert p.pliron_ir().count("rivet.scan") == 1
        carry, ys = p.freeze()(*args)
        assert carry.item() == length + 1
        np.testing.assert_array_equal(ys.numpy(), np.arange(1, length + 1))
    assert sizes[0] == sizes[1]


def test_loop_batch_streams_match_mapped_draws():
    key = RandomKey(22)
    x = Tensor(1.0)
    batch = Tensor([1.0, 2.0, 3.0])
    draw = make_ir(lambda a: a.random_uniform(key), x)
    p = make_ir(lambda a: fori_loop(0, 2, lambda i, c: c.random_uniform(key), a), x)
    for mode in ("same", "different"):
        q = p.vmap(3, randomness=mode)
        expected = draw.vmap(3, randomness=mode)(batch)
        np.testing.assert_array_equal(q.freeze()(batch).numpy(), expected.numpy())
        assert q.effects[0].batch_rank == int(mode == "different")
