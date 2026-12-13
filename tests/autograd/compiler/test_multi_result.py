"""Operation-level SSA identities are independent of execution slots."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import FrozenBuilder, make_ir, scan, while_loop


def test_scan_keeps_one_producer_across_transforms_and_freeze():
    args = Tensor(1.0), Tensor([2.0, 3.0])

    def f(c, xs):
        a, ys = scan(lambda t, x: (t + x, t * x), c, xs)
        return ys, a, ys

    p = make_ir(f, *args)
    for program in (p, p.pruned(), p.optimized(), p.freeze(), p.freeze(cse=True)):
        assert program.instruction_count == 1
        (op,) = program.operations
        assert op.name == "scan" and op.operands == [0, 1] and op.results == [2, 3]
        assert program.outputs == [3, 2, 3]
        assert program.values[0].producer.argument == 0
        assert program.values[2].spec.shape == ()
        assert program.values[3].spec.shape == (2,)
        assert [v.producer.operation for v in program.values[2:]] == [0, 0]
        assert [v.producer.result for v in program.values[2:]] == [0, 1]
        ys, carry, again = program(*args)
        np.testing.assert_array_equal(ys.numpy(), [2, 9])
        assert carry.item() == 6 and again.same_storage(ys)

    q = p.vmap(2, (0, None)).freeze(cse=True)
    assert [op.name for op in q.operations].count("scan") == 1
    ys, carry, _ = q(Tensor([1.0, 2.0]), args[1])
    np.testing.assert_array_equal(carry.numpy(), [6, 7])
    np.testing.assert_array_equal(ys.numpy(), [[2, 9], [4, 12]])


def test_calls_keep_unused_results_and_nested_output_order():
    x = Tensor(2.0)
    triple = make_ir(lambda t: (t.square(), -t, t), x).freeze()
    builder = FrozenBuilder(triple.input_specs)
    with pytest.raises(ValueError, match="operand"):
        builder.call(triple, [4])
    with pytest.raises(ValueError, match="result"):
        builder.call(triple, [0], outputs=[3])
    assert builder.call(triple, [0]) == [1, 2, 3]
    assert builder.call(triple, [1], outputs=[1, 0]) == [4, 5]
    with pytest.raises(ValueError, match="output"):
        builder.finish([6])
    q = builder.finish([4, 5, 5])
    assert q.source_indices == [0, 1]
    assert q.operations[1].operands == [1]
    assert q.operations[1].results == [4, 5]
    assert q.outputs == [4, 5, 5]
    assert q.values[5].producer.operation == 1
    assert q.values[5].producer.result == 1
    assert [v.item() for v in q(x)] == [-4, 16, 16]
    assert q.as_program().vjp()(x, (Tensor(1.0),) * 3)[0].item() == 60

    wrapper = FrozenBuilder(q.input_specs)
    assert wrapper.call(q, [0], outputs=[2, 0]) == [1, 2]
    nested = wrapper.finish([1, 2])
    assert nested.pliron_ir().count("rivet.call") == 3
    for run in (nested, nested.compile()):
        assert [v.item() for v in run(x)] == [16, -4]


def test_zero_result_call_retains_guard_without_consuming_value_id():
    x = Tensor(2.0)
    guard = make_ir(
        lambda t: while_loop(lambda a: a.lt_scalar(1), lambda a: a, t, max_steps=0),
        x,
    ).freeze()
    b = FrozenBuilder(guard.input_specs)
    assert b.call(guard, [0], outputs=[]) == []
    check = b.finish([])
    assert check(x) == ()
    assert len(check.values) == 1
    assert check.operations[0].results == []
    assert check.effects[0].path == [0, 0, 0]
    assert b.call(make_ir(lambda a: a.square(), x).freeze(), [0]) == [1]
    q = b.finish([1])
    assert q(x)[0].item() == 4
    assert q.values[1].producer.operation == 1
    assert check.instruction_count == 1
    for run in (check, q, q.compile()):
        with pytest.raises(ValueError, match="max_steps"):
            run(Tensor(0.0))


def test_partial_scan_results_and_sources_remain_separate_from_slots():
    c = Tensor(1.0)
    xs = Tensor([2.0, 3.0])

    def f(a, x):
        _, ys = scan(lambda state, t: (state + t, state * t), a, x)
        return ys.sum()

    p = make_ir(f, c, xs)
    for q in (p, p.pruned(), p.optimized(), p.freeze(cse=True)):
        first, second = q.operations
        assert first.results == [2, 3]
        assert second.operands == [3]
        assert second.results == [4]
        assert second.source == 1
        assert q.outputs == [4]
        assert q(c, xs).item() == 11
    dc, dx = p.grad()(c, xs)
    assert dc.item() == 5
    np.testing.assert_array_equal(dx.numpy(), [4, 3])
    assert p.partial_eval([True, False]).run(c, xs).item() == 11


def test_aliasing_returns_have_distinct_ids_and_equal_tensor_handles():
    v = Tensor([1.0, 2.0])
    body = make_ir(lambda a: (a, a.sum()), v).freeze()
    b = FrozenBuilder(body.input_specs)
    assert b.call(body, [0], outputs=[1, 0, 1]) == [1, 2, 3]
    p = b.finish([3, 2, 1])
    assert p.values[1].spec.shape == ()
    assert p.values[2].spec.shape == (2,)
    assert p.values[3].producer.result == 2
    right, middle, left = p(v)
    assert right.same_storage(left)
    assert middle.same_storage(v)
    assert left.item() == 3
