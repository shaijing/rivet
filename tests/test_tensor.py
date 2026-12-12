import numpy as np
import pytest

from rivet import Tensor, linalg


@pytest.mark.parametrize("dtype", ["uint8", "uint32", "int16", "int32", "int64", "float16", "float32", "float64"])
def test_tensor_owns_imported_numpy_data(dtype):
    original = np.arange(12, dtype=dtype).reshape(3, 4)[:, ::-1]
    expected = original.copy()
    tensor = Tensor.from_numpy(original)
    original[...] = 0
    assert tensor.shape == (3, 4)
    assert tensor.strides == (4, 1)
    assert tensor.dtype == dtype
    assert tensor.device == "cpu"
    np.testing.assert_array_equal(tensor.numpy(), expected)


def test_tensor_view_export_preserves_aliases_and_lifetime():
    source = Tensor([[0, 1, 2], [3, 4, 5]], dtype="int32")
    root = source.numpy()
    view = source.transpose(0, 1).narrow(0, 1, 2)
    array = np.asarray(view)
    dlpack = np.from_dlpack(view)
    assert isinstance(view, Tensor) and not view.is_contiguous()
    assert array.ctypes.data == dlpack.ctypes.data
    assert np.shares_memory(root, array)
    assert not array.flags.writeable
    assert view.strides == (1, 3)
    del source, view
    np.testing.assert_array_equal(array, [[1, 4], [2, 5]])
    np.testing.assert_array_equal(dlpack, array)


def test_tensor_integer_index_keeps_permuted_view():
    array = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    view = Tensor.from_numpy(array).permute([0, 2, 1])
    for index in (0, -1):
        row = view[index]
        assert row.strides == (1, 4)
        assert np.shares_memory(view.numpy(), row.numpy())
        np.testing.assert_array_equal(row.numpy(), array[index].T)
    for index in (-3, 2):
        with pytest.raises(IndexError):
            _ = view[index]


def test_tensor_operations_and_linalg_keep_native_results():
    a = Tensor([[1, 2], [3, 4]], dtype="float32")
    ones = Tensor.ones((2, 2))
    product = a @ ones
    assert isinstance(product, Tensor)
    np.testing.assert_array_equal(product.numpy(), [[3, 3], [7, 7]])
    assert isinstance(linalg.matmul(a, ones.numpy()), Tensor)
    assert isinstance(linalg.matmul(a.numpy(), ones.numpy()), np.ndarray)
    assert isinstance(linalg.addmm(ones, a, a), Tensor)
    np.testing.assert_array_equal((a + ones).sum(1, keepdim=True).numpy(), [[5], [9]])
    assert Tensor.stack([a[0], a[-1]]).shape == a.shape
    assert Tensor.cat([a, a]).shape == (4, 2)
    assert a.reshape((4,)).astype("int32").dtype == "int32"
    with pytest.raises(IndexError):
        _ = a[-3]


def test_tensor_cumsum_on_offset_transposed_view():
    array = np.arange(24, dtype=np.int32).reshape(4, 6)
    view = Tensor.from_numpy(array).narrow(0, 1, 3).transpose(0, 1)
    for dim in (0, 1):
        result = view.cumsum(dim)
        assert result.dtype == view.dtype
        assert result.is_contiguous()
        np.testing.assert_array_equal(
            result.numpy(), np.cumsum(array[1:].T, axis=dim, dtype=array.dtype)
        )


def test_tensor_index_select_on_gapped_and_transposed_views():
    array = np.arange(24, dtype=np.int32).reshape(4, 6)
    view = Tensor.from_numpy(array).narrow(1, 1, 3)
    indexes = Tensor([[99, 2], [99, 0], [99, 2]], dtype="int32").transpose(0, 1)[1]
    sliced = array[:, 1:4]
    np.testing.assert_array_equal(view.contiguous().numpy(), sliced)
    np.testing.assert_array_equal(view.index_select(indexes, 0).numpy(), sliced[[2, 0, 2]])
    np.testing.assert_array_equal(
        view.transpose(0, 1).index_select(indexes, 0).numpy(), sliced.T[[2, 0, 2]]
    )


def test_tensor_contiguous_axis_reductions():
    array = np.arange(12, dtype=np.float32).reshape(3, 4)
    view = Tensor.from_numpy(array).narrow(1, 1, 3)
    for name in ("sum", "min", "max", "argmin", "argmax", "mean", "var"):
        options = {"ddof": 1} if name == "var" else {}
        expected = getattr(np, name)(array[:, 1:], axis=1, keepdims=True, **options)
        np.testing.assert_array_equal(getattr(view, name)(1, keepdim=True).numpy(), expected)


def test_tensor_extreme_shapes_check_size_before_allocation():
    maximum = int(np.iinfo(np.uintp).max)
    for constructor in (Tensor.zeros, Tensor.ones):
        with pytest.raises(RuntimeError, match="storage access out of bounds"):
            constructor((maximum,), dtype="float32")
        with pytest.raises(RuntimeError, match="allocation failed"):
            constructor((maximum,), dtype="uint8")
        for shape in ((maximum, 2, 0), (0, maximum, 2)):
            tensor = constructor(shape, dtype="uint8")
            assert tensor.shape == shape
            assert tensor.reshape((0,)).numpy().size == 0
    with pytest.raises(RuntimeError, match="storage access out of bounds"):
        Tensor.ones((1,), dtype="float32").broadcast_to((maximum,))
