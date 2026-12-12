"""Fixed integer maps, prefix gathers, and repeated additive destinations."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import Primitive, TensorSpec, linear_transpose, linearize, make_ir


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("shared", [True, False])
def test_fixed_read_and_add_are_transposes(dtype, shared):
    ids = (
        Tensor([2, 0, 2], dtype="int64")
        if shared
        else Tensor([[2, 0, 2], [1, 1, 0]], dtype="int32")
    )
    x = Tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=dtype)
    seed = Tensor([[1, 2, 3], [4, 5, 6]], dtype=dtype)
    expected = [[3, 1, 3], [7, 5, 7] if shared else [6, 6, 5]]
    scattered = np.array([[2, 0, 4, 0], [5, 0, 10, 0] if shared else [6, 9, 0, 0]])

    def read(a):
        return a.index_select(ids, -1) if shared else a.gather(ids, -1)

    def add(a, s):
        return a.index_add(ids, s, 1) if shared else a.scatter_add(ids, s, 1)

    p = make_ir(read, x)
    _, staged = p.linearize()(x)
    _, eager = linearize(read, x)
    for forward in (p.verify_linear(), staged, eager.verified()):
        reverse = linear_transpose(forward)
        np.testing.assert_array_equal(forward(x).numpy(), expected)
        np.testing.assert_array_equal(reverse(seed)[0].numpy(), scattered)
        np.testing.assert_array_equal(linear_transpose(reverse)(x).numpy(), expected)
    q = make_ir(add, x, seed)
    _, staged = q.linearize()(x, seed)
    _, eager = linearize(add, x, seed)
    for forward in (q.verify_linear(), staged, eager.verified()):
        np.testing.assert_array_equal(forward(x, seed).numpy(), x.numpy() + scattered)
        base, source = linear_transpose(forward)(x)
        np.testing.assert_array_equal(base.numpy(), x.numpy())
        np.testing.assert_array_equal(source.numpy(), expected)

    batch = Tensor.from_numpy(np.stack([seed.numpy(), -seed.numpy()]))
    result = q.vmap(2, in_axes=(None, 0))(x, batch)
    np.testing.assert_array_equal(
        result.numpy(), [x.numpy() + scattered, x.numpy() - scattered]
    )
    np.testing.assert_array_equal(
        p.vmap(2)(result).numpy(),
        [read(add(x, seed)).numpy(), read(add(x, -seed)).numpy()],
    )


def test_prefix_gather_has_zero_suffix_but_binary_scatter_requires_complete_lanes():
    ids = Tensor([[1, 1]], dtype="int16")
    x = Tensor([[2.0, 3.0], [4.0, 5.0]])
    seed = Tensor([[7.0, 11.0]])
    options = {"shape": x.shape, "indexes": ids, "dim": 1}
    op = Primitive("gather", **options)
    assert op.infer(TensorSpec.of(x)) == TensorSpec.of(seed)
    np.testing.assert_array_equal(op.execute(x).numpy(), [[3, 3]])
    transposed = Primitive("scatter_add", **options, zero_base=True)
    assert transposed.arity == 1
    np.testing.assert_array_equal(transposed.execute(seed).numpy(), [[0, 18], [0, 0]])
    with pytest.raises(ValueError):
        make_ir(lambda a, s: a.scatter_add(ids, s, 1), x, seed)
    p = make_ir(lambda a: a.gather(ids, 1), x)
    np.testing.assert_array_equal(p.vjp()(x, seed)[0].numpy(), [[0, 18], [0, 0]])


def test_optimizer_keeps_distinct_index_axes_and_values():
    i = Tensor([0, 0], dtype="int32")
    j = Tensor([1, 1], dtype="int32")
    x = Tensor([[1.0, 2.0], [3.0, 4.0]])
    p = make_ir(
        lambda a: (a.index_select(i, 0), a.index_select(i, 1), a.index_select(j, 1)), x
    )
    a, b, c = p.optimized()(x)
    np.testing.assert_array_equal(a.numpy(), [[1, 2], [1, 2]])
    np.testing.assert_array_equal(b.numpy(), [[1, 1], [3, 3]])
    np.testing.assert_array_equal(c.numpy(), [[2, 2], [4, 4]])


def test_empty_select_and_invalid_fixed_indices():
    x = Tensor([[1.0, 2.0], [3.0, 4.0]])
    ids = Tensor.zeros((0,), dtype="int64")
    forward = make_ir(lambda a: a.index_select(ids, 1), x).verify_linear()
    empty = forward(x)
    assert empty.shape == (2, 0)
    np.testing.assert_array_equal(
        linear_transpose(forward)(empty)[0].numpy(), np.zeros((2, 2))
    )
    for bad in [Tensor([1.0]), Tensor([-1], dtype="int32"), Tensor([2], dtype="int64")]:
        with pytest.raises(ValueError):
            make_ir(lambda a, idx=bad: a.index_select(idx, 1), x)
    with pytest.raises(ValueError):
        make_ir(lambda a: a.gather(ids, 1), x)
    with pytest.raises(ValueError):
        Primitive("index_add", indexes=ids, dim=1, shape=x.shape).infer(
            TensorSpec.of(x), TensorSpec.of(x)
        )


def test_partial_activity_preserves_the_derivative_and_rejects_affine_offsets():
    from rivet.autograd import AutogradError

    base = Tensor([1.0, 2.0, 3.0])
    source = Tensor([4.0, 5.0])
    ids = Tensor([2, 2], dtype="int64")

    def update_base(x):
        return x.index_add(ids, source, 0)

    def update_source(s):
        return base.index_add(ids, s, 0)

    _, db = linearize(update_base, base)
    _, ds = linearize(update_source, source)
    np.testing.assert_array_equal(db.verified()(base).numpy(), base.numpy())
    np.testing.assert_array_equal(ds.verified()(source).numpy(), [0, 0, 9])
    np.testing.assert_array_equal(
        linear_transpose(ds.verified())(base)[0].numpy(), [3, 3]
    )
    with pytest.raises(AutogradError):
        linear_transpose(update_base, base)
    with pytest.raises(AutogradError):
        linear_transpose(update_source, source)
    with pytest.raises(AutogradError):
        make_ir(update_base, base).verify_linear()


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_native_index_maps_with_scratch_and_repeated_destinations(dtype):
    x = Tensor([[1, 2, 3], [4, 5, 6]], dtype=dtype)
    ids = Tensor([2, 0, 2], dtype="int64")

    def f(a):
        src = (a + a).index_select(ids, 1)
        return a.index_add(ids, src, 1).square()

    p = make_ir(f, x)
    y = p.compile()(x)
    expected = x.numpy() * [3, 1, 5]
    np.testing.assert_array_equal(y.numpy(), expected**2)
    (dx,) = p.vjp().compile()(x, x.ones_like())
    np.testing.assert_array_equal(dx.numpy(), 2 * expected * [3, 1, 5])
    empty = Tensor([], dtype="int64")
    g = make_ir(lambda a: a.index_select(empty, 1), x)
    seed = Tensor.zeros((2, 0), dtype=dtype)
    (zero,) = g.vjp().compile()(x, seed)
    np.testing.assert_array_equal(zero.numpy(), np.zeros((2, 3)))
