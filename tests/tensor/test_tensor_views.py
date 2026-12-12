import gc
import itertools
import sys

import numpy as np
import pytest

from rivet import Tensor


def test_basic_slicing_matches_numpy_on_a_permuted_view():
    data = np.arange(108, dtype=np.int32).reshape(6, 3, 6)
    tensor = Tensor.from_numpy(data).transpose(0, 1)
    expected = data.transpose(1, 0, 2)
    for key in [
        (slice(None), slice(1, 5, 2), ..., None),
        (None, -2, ..., np.int64(-1)),
        (..., 2, None, 3),
        (2, -1, -1),
        (slice(5, 2),),
        (),
        ...,
    ]:
        result = tensor[key]
        assert result.same_storage(tensor)
        np.testing.assert_array_equal(result.numpy(), expected[key])
        if result.size:
            assert np.shares_memory(result.numpy(), tensor.numpy())


def test_step_bounds_and_reverse_copies():
    data = np.arange(30, dtype=np.int32).reshape(5, 6)
    tensor = Tensor.from_numpy(data)
    for start, stop, step in itertools.product(
        (None, -7, -1, 0, 4, 8), (None, -7, -1, 0, 4, 8), (-3, -1, 1, 2)
    ):
        result = tensor[:, start:stop:step]
        np.testing.assert_array_equal(result.numpy(), data[:, start:stop:step])
        assert result.same_storage(tensor) == (step > 0)
    np.testing.assert_array_equal(tensor[-(10**50) : 10**50 : 10**50].numpy(), data[:1])
    np.testing.assert_array_equal(tensor[:: -(10**50)].numpy(), data[-1:])
    result = tensor[4:0:-2, None, ::-2]
    assert result.is_contiguous()
    assert result.storage_bytes == result.logical_bytes == 24
    np.testing.assert_array_equal(result.numpy(), data[4:0:-2, None, ::-2])
    broadcast = tensor[:1].broadcast_to((3, 6))
    np.testing.assert_array_equal(
        broadcast[::-1, ::-1].numpy(), broadcast.numpy()[::-1, ::-1]
    )


def test_invalid_indices_and_scalar_selection():
    tensor = Tensor.ones((2, 3))
    for key in [(..., ...), (1, 0, 0), (0, -4), 2, 10**50]:
        with pytest.raises(IndexError):
            _ = tensor[key]
    with pytest.raises(ValueError, match="step"):
        _ = tensor[:, ::0]
    np.testing.assert_array_equal(tensor[[1]].numpy(), tensor.numpy()[[1]])
    for key in [True, [1.5], 0.5, slice(1.5)]:
        with pytest.raises(TypeError):
            _ = tensor[key]
    scalar = tensor[0, 0]
    assert scalar[()].shape == ()
    assert scalar[None, ..., None].shape == (1, 1)
    with pytest.raises(IndexError):
        _ = scalar[0]


@pytest.mark.parametrize("method", ["reshape", "view"])
def test_inference_rules(method):
    x = Tensor.ones((3, 4))
    change_shape = getattr(x, method)
    assert change_shape((2, -1, 3)).shape == (2, 2, 3)
    for shape in [(-1, -1), (-2, 6), (5, -1), (2, 3), (sys.maxsize, 3, -1)]:
        with pytest.raises(ValueError):
            change_shape(shape)
    empty = getattr(x[:0], method)
    assert empty((-1, 4)).shape == (0, 4)
    assert empty((2 * sys.maxsize + 1, 0)).size == 0
    with pytest.raises(ValueError):
        empty((0, -1))


def test_view_requires_compatible_strides_and_reshape_preserves_order():
    x = Tensor.from_numpy(np.arange(24, dtype=np.float32).reshape(4, 6))
    stepped = x[:, 1::2].view((-1,))
    assert stepped.same_storage(x) and stepped.strides == (2,)
    np.testing.assert_array_equal(stepped.numpy(), np.arange(1, 24, 2))
    for y in (x.transpose(0, 1), x[:1].broadcast_to((3, 6)), x.unfold(1, 3, 1)):
        assert y.view((1, *y.shape, 1)).same_storage(x)
        with pytest.raises(ValueError, match="strides"):
            y.view((-1,))
        flat = y.reshape((-1,))
        assert not flat.same_storage(y)
        np.testing.assert_array_equal(flat.numpy(), y.numpy().reshape(-1))


def test_copy_and_storage_lifetimes():
    x = Tensor.from_numpy(np.arange(1000, dtype=np.int32))
    tiny = x[8:10]
    del x
    assert tiny.storage_bytes == 4000 and tiny.logical_bytes == 8
    assert tiny.contiguous().same_storage(tiny)
    assert tiny.astype("int32").same_storage(tiny)
    assert tiny.to_device("cpu").same_storage(tiny)
    with pytest.raises(ValueError):
        tiny.to_device("unknown:0")
    full = tiny.copy()
    compact = tiny.force_contiguous()
    assert not full.same_storage(tiny) and full.storage_bytes == 4000
    assert not compact.same_storage(tiny) and compact.storage_bytes == 8
    assert tiny.is_uniquely_owned()
    for export in (np.asarray, np.from_dlpack):
        borrowed = export(tiny)
        assert not tiny.is_uniquely_owned()
        assert not borrowed.flags.writeable
        np.testing.assert_array_equal(borrowed, [8, 9])
        del borrowed
        gc.collect()
        assert tiny.is_uniquely_owned()
    array = tiny.numpy()
    del tiny
    gc.collect()
    np.testing.assert_array_equal(array, [8, 9])
