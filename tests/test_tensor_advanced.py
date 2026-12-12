import gc
import operator

import numpy as np
import pytest

from rivet import Tensor


def test_split_move_and_insert_views():
    a = np.arange(30).reshape(2, 3, 5).transpose(1, 0, 2)
    x = Tensor.from_numpy(a.transpose(1, 0, 2)).swap_dims(0, 1)
    sections = x.split(2, dim=-1)
    assert [y.shape for y in sections] == [(3, 2, 2), (3, 2, 2), (3, 2, 1)]
    assert all(y.same_storage(x) for y in sections)
    sizes = x.split_with_sizes([0, 1, 0, 4], -1)
    assert [part.size for part in sizes] == [0, 6, 0, 24]
    np.testing.assert_array_equal(Tensor.cat(sizes, -1).numpy(), a)
    for source, dest in [(0, -1), ([0, 2], [1, 0]), ([-1, -3], [0, -2])]:
        y = x.movedim(source, dest)
        assert y.same_storage(x)
        np.testing.assert_array_equal(y.numpy(), np.moveaxis(a, source, dest))
    y = x.unsqueeze_dims([0, -1, 2])
    assert y.shape == (1, 3, 1, 2, 5, 1)
    z = y.squeeze_dims([-1, 1, 2, 0])
    assert z.same_storage(x) and z.strides == x.strides
    np.testing.assert_array_equal(z.numpy(), a)
    with pytest.raises(ValueError):
        x.split(0)
    with pytest.raises(ValueError):
        x.split_with_sizes([1, 1])
    with pytest.raises(ValueError):
        x.movedim([0, 0], [1, 2])
    with pytest.raises(ValueError):
        x.unsqueeze_dims([0, -5])


def test_dim_iterator_keeps_input_alive_without_collecting_rows():
    x = Tensor.arange(12).reshape([3, 4]).t()
    items = x.iter_dim(-1)
    assert iter(items) is items
    assert operator.length_hint(items) == 3
    assert next(items).same_storage(x)
    assert operator.length_hint(items) == 2
    del x
    gc.collect()
    assert [y.numpy().tolist() for y in items] == [
        [[4], [5], [6], [7]],
        [[8], [9], [10], [11]],
    ]
    assert list(Tensor.zeros([0, 4]).iter_dim(0)) == []


def test_interleave_repeats_and_multi_roll():
    a = np.arange(6).reshape(2, 3)
    x = Tensor.from_numpy(a)
    np.testing.assert_array_equal(x.repeat_dim(-1, 2).numpy(), np.tile(a, (1, 2)))
    for counts in [2, 0, [2, 0, 1], Tensor([2, 0, 1])]:
        result = x.repeat_interleave(counts, -1)
        ref = counts.numpy() if isinstance(counts, Tensor) else counts
        np.testing.assert_array_equal(result.numpy(), np.repeat(a, ref, axis=-1))
    np.testing.assert_array_equal(
        x.roll([1, -1], [0, -1]).numpy(), np.roll(a, (1, -1), axis=(0, -1))
    )
    np.testing.assert_array_equal(x.roll(1, [0, 1]).numpy(), np.roll(a, 1, axis=(0, 1)))
    assert x.roll_dims([], []).same_storage(x)
    with pytest.raises(ValueError):
        x.repeat_interleave([2, -1, 1], 1)
    with pytest.raises(ValueError):
        x.roll([1], [0, 1])
    with pytest.raises(ValueError):
        x.roll_dims([0, 1], [0, -2])


@pytest.mark.parametrize(
    "dtype",
    ["uint8", "uint32", "int16", "int32", "int64", "float16", "float32", "float64"],
)
def test_slice_assignment_reads_original_views(dtype):
    a = np.arange(24, dtype=dtype).reshape(4, 6).T
    x = Tensor.from_numpy(a.T).t()
    cases = [
        ((slice(None, None, -1), slice(None)), x),
        ((slice(None, None, -2), None, slice(1, None, 2)), x[0, 1::2]),
        ((slice(0, 0),), x[1]),
        ((-1, Ellipsis), x[0]),
        ((-1, -1), x[0, 0]),
    ]
    for key, src in cases:
        expected = a.copy()
        expected[key] = src.numpy()
        result = x.slice_assign(key, src)
        assert result.is_contiguous() and not result.same_storage(x)
        np.testing.assert_array_equal(result.numpy(), expected)
        np.testing.assert_array_equal(x.numpy(), a)
    repeated = x[:1].broadcast_to((4, 4))
    filled = repeated.slice_fill((slice(None, None, 2), -1), 7)
    expected = repeated.numpy().copy()
    expected[::2, -1] = 7
    np.testing.assert_array_equal(filled.numpy(), expected)
    with pytest.raises(ValueError):
        x.slice_fill(slice(None, None, 0), 0)
    with pytest.raises(ValueError):
        x.slice_assign(0, x)


def test_nd_index_updates_and_duplicates():
    a = np.arange(24, dtype=np.int64).reshape(3, 2, 4).transpose(1, 0, 2)
    x = Tensor.from_numpy(a.swapaxes(0, 1)).transpose(0, 1)
    coordinates = Tensor([[0, 1, 0], [1, 2, 1]], dtype="int16").t()
    keys = tuple(coordinates.numpy().T)
    np.testing.assert_array_equal(x.gather_nd(coordinates).numpy(), a[keys])
    updates = Tensor([[7], [8], [9]])
    for add in (False, True):
        result = x.scatter_nd(coordinates, updates, add=add)
        expected = a.copy()
        if add:
            np.add.at(expected, keys, updates.numpy())
        else:
            expected[keys] = updates.numpy()
        np.testing.assert_array_equal(result.numpy(), expected)
        assert not result.same_storage(x)
    np.testing.assert_array_equal(
        x.take(coordinates, -2).numpy(), np.take(a, coordinates.numpy(), axis=-2)
    )
    assert x.take(Tensor(1), -1).shape == (2, 3)
    expected = a.copy()
    expected[:, [1, 0, 1], :] = updates.numpy()
    np.testing.assert_array_equal(
        x.select_assign(Tensor([1, 0, 1]), updates, 1).numpy(), expected
    )
    np.testing.assert_array_equal(x.numpy(), a)
    assert x.gather_nd(Tensor.zeros((0, 2), dtype="int64")).shape == (0, 4)
    assert x.gather_nd(Tensor.zeros((2, 0), dtype="int64")).shape == (2, *a.shape)
    for indexes in [Tensor([[-1]]), Tensor([[2]])]:
        with pytest.raises(IndexError):
            x.gather_nd(indexes)
        with pytest.raises(IndexError):
            x.scatter_nd(indexes, Tensor(1))
    with pytest.raises(ValueError):
        x.gather_nd(Tensor([0.0]))
    with pytest.raises(ValueError):
        x.gather_nd(Tensor([1, 1, 0, 0]))


def test_advanced_array_axes_and_mask_selection():
    a = np.arange(120).reshape(2, 3, 4, 5)
    x = Tensor.from_numpy(a)
    m = Tensor([0, 1, 0, 2, 0], dtype="uint8")
    np.testing.assert_array_equal(
        x[m].numpy(), a[np.broadcast_to(m.numpy() != 0, a.shape)]
    )
    assert not x[m].same_storage(x)
    i = Tensor([[-1], [0]])
    j = Tensor([0, 2, 1], dtype="int32")
    reverse = slice(None, None, -1)
    for key in [
        (i, reverse, j, Ellipsis),
        (None, slice(None), i, j, reverse),
        (slice(None), i, Ellipsis, j),
        (0, reverse, j),
        (None, 0, Ellipsis, j),
        (i, None, Ellipsis, 1),
        (j[:0],),
        (i, 1, j),
        (Tensor(0), Ellipsis, j),
        (1, 1, Tensor(-2), -1),
    ]:
        numpy_key = tuple(y.numpy() if isinstance(y, Tensor) else y for y in key)
        result = x[key]
        assert result.is_contiguous() and not result.same_storage(x)
        np.testing.assert_array_equal(result.numpy(), a[numpy_key])
    with pytest.raises(IndexError):
        _ = x[Tensor([-3])]
    with pytest.raises(ValueError):
        _ = x[m, 1]
