"""A random SSA instruction carries a static key until its axes are fixed."""

import numpy as np
import pytest

from rivet import RandomKey, Tensor
from rivet.autograd import Primitive, TensorSpec, linear_transpose, make_ir, vmap


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("outer", ["same", "different"])
@pytest.mark.parametrize("inner", ["same", "different"])
def test_nested_static_keys_and_nonleading_axis(dtype, outer, inner):
    key = RandomKey(1234)
    x = Tensor.zeros((4, 2, 3), dtype=dtype)
    calls = []

    def lane(t):
        calls.append(t.shape)
        return t.random_uniform(key), t.random_normal(key)

    row = vmap(lane, -1, 0, randomness=inner, strategy="program")
    fn = vmap(row, 1, 0, randomness=outer)
    p = make_ir(fn, x).optimized()
    assert calls == [(4,)]
    draws = [op for op, _, _ in p.instructions if op.random_key is not None]
    assert [op.name for op in draws] == ["random_uniform", "random_normal"]
    for op in draws:
        assert op.arity == 0 and op.random_key == key
        assert op.random_batch_rank == (outer, inner).count("different")
    expected = np.empty((2, 2, 3, 4), dtype=dtype)
    for i in range(2):
        parent = key if outer == "same" else key.fold_in(i)
        for j in range(3):
            stream = parent if inner == "same" else parent.fold_in(j)
            expected[0, i, j] = stream.uniform((4,), dtype=dtype).numpy()
            expected[1, i, j] = stream.normal((4,), dtype=dtype).numpy()
    for outputs in (p(x), p(x)):
        for value, reference in zip(outputs, expected, strict=True):
            np.testing.assert_array_equal(value.numpy(), reference, strict=True)
    assert calls == [(4,)]


def test_random_primitive_optimization_and_policy():
    key = RandomKey(86)
    op = Primitive("random_normal", shape=(2,), dtype="float64", key=key)
    assert op.infer() == TensorSpec((2,), dtype="float64")
    np.testing.assert_array_equal(
        op.execute().numpy(), key.normal((2,), dtype="float64").numpy()
    )
    x = Tensor.ones((2,), dtype="float64")
    lane = make_ir(lambda t: t.random_normal(key), x).optimized()
    assert lane.residuals == []
    _, no_input_dependency = lane.linearize()(x)
    np.testing.assert_array_equal(no_input_dependency(x).numpy(), np.zeros(2))
    with pytest.raises(ValueError, match="random"):
        lane.vmap(3)
    with pytest.raises(ValueError, match="unmapped"):
        lane.vmap(3, out_axes=None, randomness="different")

    batch = Tensor.ones((3, 2), dtype=x.dtype)
    shared = lane.vmap(3, out_axes=None, randomness="same")
    np.testing.assert_array_equal(shared(batch).numpy(), lane(x).numpy())
    mapped = vmap(lane, randomness="split")
    expected = np.stack([k.normal((2,), dtype=x.dtype).numpy() for k in key.split(3)])
    np.testing.assert_array_equal(mapped(batch).numpy(), expected)
    assert mapped(Tensor.ones((0, 2), dtype=x.dtype)).shape == (0, 2)


def test_distinguish_stream_axes_from_sample_axes_after_optimization():
    key = RandomKey(89)
    x = Tensor.ones((3, 4), dtype="float64")
    each = vmap(lambda t: t.random_uniform(key), randomness="different")
    p = make_ir(lambda t: (each(t), t.random_uniform(key)), x).optimized()
    assert sorted(op.random_batch_rank for op, _, _ in p.instructions) == [0, 1]
    split, flat = p(x)
    np.testing.assert_array_equal(
        split.numpy(),
        np.stack([k.uniform((4,), dtype=x.dtype).numpy() for k in key.split(3)]),
    )
    np.testing.assert_array_equal(
        flat.numpy(), key.uniform(x.shape, dtype=x.dtype).numpy()
    )


def test_compiled_key_and_transposed_map_share_draws():
    key = RandomKey(83)
    x = Tensor.ones((3, 2), dtype="float64")
    lane = make_ir(lambda a: a * a.random_normal(key), x[0])
    p = lane.vmap(3, randomness="different")
    compiled = p.compile()
    y, linear = p.linearize()(x)
    adjoint = linear_transpose(linear)
    verified = p.verify_linear()
    expected = np.stack([k.normal((2,), dtype=x.dtype).numpy() for k in key.split(3)])
    for value in (
        y,
        compiled(x),
        linear(x),
        adjoint(x)[0],
        linear_transpose(adjoint)(x),
    ):
        np.testing.assert_array_equal(value.numpy(), expected)
    np.testing.assert_array_equal(verified(x).numpy(), expected)
    np.testing.assert_array_equal(linear_transpose(verified)(x)[0].numpy(), expected)
    np.testing.assert_array_equal(compiled(x + x).numpy(), 2 * expected)


def test_compiled_lane_selects_stream_at_call_and_saves_it_for_backward():
    from rivet.autograd import vjp

    key = RandomKey(539)
    x = Tensor.ones((5, 3), dtype="float64")
    lane = make_ir(lambda t: t * t.random_uniform(key), x[0])
    compiled = lane.compile()
    mapped = vmap(compiled, randomness="different")
    values, pull = vjp(mapped, x + x)
    expected = np.stack(
        [key.fold_in(i).uniform((3,), dtype=x.dtype).numpy() for i in range(5)]
    )
    np.testing.assert_array_equal(values.numpy(), 2 * expected)
    # A call outside the mapping uses the original parent. This must not
    # replace the five streams associated with the previous pullback.
    np.testing.assert_array_equal(
        compiled(x[0]).numpy(), key.uniform((3,), dtype=x.dtype).numpy()
    )
    np.testing.assert_array_equal(pull(x).numpy(), expected)
    np.testing.assert_array_equal(pull(x + x).numpy(), 2 * expected)
