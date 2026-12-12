import gc
import sys

import numpy as np
import pytest

from rivet import Tensor


def test_empty_tail_exports_ignore_offsets_beyond_storage():
    source = Tensor.zeros((2, 3), dtype="int32")
    # Cropping the columns before taking an empty tail places its logical
    # origin beyond even the one-past-the-end storage address.
    tail = source.narrow(1, 1, 2).narrow(0, 2, 0)
    array = tail.numpy()
    assert array.ctypes.data == source.numpy().ctypes.data
    assert array.strides == (12, 4)
    assert array.base is not None and not array.flags.writeable
    dlpack = np.from_dlpack(tail)
    del tail, source
    gc.collect()
    for result in (array, dlpack):
        assert result.shape == (0, 2)
        assert result.dtype == np.int32
        assert result.size == 0


@pytest.mark.parametrize("export", [np.asarray, np.from_dlpack])
def test_export_keeps_offset_broadcast_view_alive(export):
    source = Tensor([[1, 2, 3]], dtype="int32")
    view = source.narrow(1, 1, 2).broadcast_to((4, 2))
    result = export(view)
    assert result.ctypes.data == source.numpy().ctypes.data + 4
    assert result.strides == (0, 4)
    assert not result.flags.writeable
    with pytest.raises(ValueError):
        result.setflags(write=True)
    del source, view
    gc.collect()
    np.testing.assert_array_equal(result, [[2, 3]] * 4)


def test_numpy_rejects_unrepresentable_byte_sizes_even_for_empty_shapes():
    large = sys.maxsize // 4 + 1
    for tensor in (
        Tensor.zeros((0, large), dtype="float32"),
        Tensor.zeros((large, 0), dtype="float32"),
        Tensor.ones((1,), dtype="float32").broadcast_to((large,)),
    ):
        with pytest.raises(ValueError, match="NumPy"):
            tensor.numpy()


def test_numpy_propagates_excessive_rank_error():
    tensor = Tensor.zeros((1,) * 65)
    with pytest.raises(ValueError):
        tensor.numpy()


@pytest.mark.skipif(sys.maxsize < 2**63 - 1, reason="requires 64-bit shapes")
def test_exports_reject_out_of_range_dimensions_and_strides():
    huge = sys.maxsize + 1
    for shape, field in (((huge, 0), "shape"), ((0, 2, huge // 2), "stride")):
        tensor = Tensor.zeros(shape, dtype="uint8")
        with pytest.raises(ValueError, match="NumPy"):
            tensor.numpy()
        with pytest.raises(ValueError, match=field):
            tensor.__dlpack__()
