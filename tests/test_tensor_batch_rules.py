"""Compare batched primitives with independent single-sample calls."""

import numpy as np
import pytest

import rivet as rv


def tensor(a):
    return rv.Tensor.from_numpy(np.ascontiguousarray(a))


def verify(fn, *arrays, axes=0):
    dims = [axes] * len(arrays) if isinstance(axes, int) else axes
    count = next(a.shape[d] for a, d in zip(arrays, dims) if d is not None)
    inputs = [tensor(a) for a in arrays]
    expected = []
    for n in range(count):
        args = [
            x if d is None else tensor(np.take(a, n, axis=d))
            for a, x, d in zip(arrays, inputs, dims)
        ]
        expected.append(fn(*args).numpy())
    mapped = rv.vmap(fn, in_axes=axes)
    for call in (mapped, rv.jit(mapped)):
        np.testing.assert_allclose(call(*inputs).numpy(), np.stack(expected), atol=1e-5)


@pytest.mark.parametrize(
    "fn",
    [
        lambda x: x.sum(),
        lambda x: x.norm(),
        lambda x: x.norm_l1(),
        lambda x: x.ones_like() + x.zeros_like(),
        lambda x: x.to_mask().any(),
        lambda x: x.mean((-1, 0), keepdim=True),
        lambda x: x.max(-1),
        lambda x: x.var_mean(-1, correction=0)[0],
        lambda x: x.log_sum_exp(-1),
        lambda x: x.cumsum(1),
        lambda x: x.softmax(-1),
        lambda x: x.reshape((-1, 2)).transpose(0, 1),
        lambda x: x.flatten_all(),
        lambda x: x[:, None, ::-1].squeeze(1),
        lambda x: x[1, 1:3],
        lambda x: x.flip([0, 1]),
        lambda x: x.pad(((1, 1), (0, 1)), "reflect"),
        lambda x: x.pad_constant(((0, 2), (1, 1)), -3.0),
    ],
)
def test_sample_axes(fn):
    verify(fn, np.arange(24, dtype=np.float32).reshape(3, 2, 4), axes=1)


def test_select_comparison_and_masked_reduction():
    x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    mask = np.uint8([[1, 0, 1, 0], [0, 1, 1, 0]])
    bias = np.arange(4, dtype=np.float32)
    verify(lambda x, m, b: m.where_cond(x, b), x, mask, bias, axes=(0, 0, None))
    verify(lambda x, b: x > b, x, bias, axes=(0, None))
    verify(lambda x, m: x.masked_mean(m), x, mask)


def test_windows_and_nested_mapping():
    x = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    starts = np.int32([[0, 1], [2, -1], [5, 3]])

    def window(x, i):
        return x.dynamic_slice(i, (2, 3))

    verify(window, x, starts)
    verify(window, x, starts[0], axes=(0, None))
    verify(window, x[0], starts, axes=(None, 0))
    verify(rv.vmap(window), np.stack([x, x + 10]), np.stack([starts, starts[::-1]]))


def test_axis_gather_and_scatter():
    x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    idx = np.int32([[[1, 3], [3, 3], [1, 0]], [[2, 1], [1, 3], [3, 3]]])
    src = x[:, :, :2] + 10
    verify(lambda x, i: x.gather(i, 1), x, idx)
    verify(lambda x, i, s: x.scatter(i, s, 1), x, idx, src)
    verify(lambda x, i, s: x.scatter_add(i, s, 1), x, idx, src)
    verify(lambda x, i: x.index_select(i, 1), x, idx[:, 1])
    verify(lambda x, i: x.take(i, 1), x, idx)
    verify(lambda x, i, s: x.index_add(i, s, 1), x, idx[:, 1], src)


def test_coordinate_gather_scatter_and_slice_updates():
    x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    idx = np.int32([[[1], [1]], [[2], [0]]])
    src = np.arange(8, dtype=np.float32).reshape(2, 4)
    verify(lambda x, i: x.gather_nd(i), x, idx)
    verify(lambda x, i, s: x.scatter_nd(i, s, add=True), x, idx, src)
    verify(lambda x, y: x.slice_assign(slice(1, 3), y), x, src)


def test_image_program():
    x = tensor(np.arange(72, dtype=np.uint8).reshape(2, 3, 4, 3))
    origins = tensor(np.int32([[0, 1], [3, 3]]))
    flags = tensor(np.uint8([1, 0]))

    def f(x, i, flag):
        y = x.image_crop(i, (2, 3), padding=1).image_flip(mask=flag)
        return y.image_normalize([0.5], [0.25]).image_layout("hwc", "chw")

    args = [x, origins, flags]
    mapped = rv.vmap(f)
    np.testing.assert_allclose(
        rv.jit(mapped)(*args).numpy(), f(*args).numpy(), atol=1e-6
    )
    hlo = rv.make_ir(mapped, args).stablehlo_ir()
    for op in ("pad", "gather", "reverse", "select", "transpose"):
        assert "stablehlo." + op in hlo
    assert "custom_call" not in hlo


def test_dynamic_slice_reduction_derivatives():
    x = rv.Tensor.ones((2, 3, 4))
    starts = tensor(np.int32([[0, 1], [1, 2]]))
    mapped = rv.vmap(lambda a, i: a.dynamic_slice(i, (2, 2)).sum())

    def f(x):
        return mapped(x, starts)

    np.testing.assert_array_equal(rv.jvp(f, x, x)[1].numpy(), [4, 4])
    np.testing.assert_array_equal(rv.jet(f, x, [x])[1][0].numpy(), [4, 4])
    expected = np.zeros(x.shape, np.float32)
    expected[0, :2, 1:3] = 1
    expected[1, 1:, 2:] = 1
    np.testing.assert_array_equal(rv.grad(lambda v: f(v).sum(), x).numpy(), expected)


def test_scatter_and_gather_with_shared_indices():
    x = np.arange(24, dtype=np.float32).reshape(3, 4, 2)
    idx = np.int32([[2, 0, 2, 1], [1, 1, 1, 0]])
    src = (x[:2] + 5).copy()
    verify(lambda x, i: x.gather(i, 0), x, idx, axes=(-1, None))
    verify(lambda x, i, v: x.scatter_add(i, v, 0), x, idx, src, axes=(2, None, 2))


def test_nested_reverse_and_reduction():
    values = np.arange(48, dtype=np.float32).reshape(2, 3, 4, 2)
    inner = rv.vmap(lambda x: x.flip([0]).sum(-1), in_axes=1, out_axes=1)
    verify(inner, values)


def test_reduction_preserves_pairs_and_empty_batch():
    f = rv.vmap(lambda x: x.var_mean(0, correction=0), in_axes=1)
    x = np.arange(24, dtype=np.float32).reshape(3, 2, 4)
    for call in (f, rv.jit(f)):
        var, mean = call(tensor(x))
        np.testing.assert_allclose(var.numpy(), x.var(axis=0), rtol=1e-6)
        np.testing.assert_allclose(mean.numpy(), x.mean(axis=0), rtol=1e-6)
    empty = rv.Tensor.ones((0, 2, 4))
    assert rv.vmap(lambda t: t.sum())(empty).shape == (0,)
