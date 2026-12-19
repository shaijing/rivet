import numpy as np
import pytest

import rivet as rv


@pytest.mark.parametrize(
    "dtype",
    [
        "uint8",
        "uint32",
        "int16",
        "int32",
        "int64",
        "float16",
        "bfloat16",
        "float32",
        "float64",
    ],
)
def test_typed_buffer_views(dtype):
    if dtype == "bfloat16":
        pytest.importorskip("ml_dtypes")
    a = np.arange(6).astype(dtype).reshape(2, 3)
    b = np.zeros_like(a)
    src, dst = rv.BufferRef(a), rv.BufferMut(b)
    for view, array in [(src, a), (dst, b)]:
        assert view.shape == (2, 3) and view.rank == 2
        assert len(view) == 6 and not view.is_empty()
        assert view.dtype == dtype and view.nbytes == a.nbytes
        flat = view.as_slice()
        assert not flat.flags.writeable and flat.shape == (6,)
        assert np.shares_memory(array, flat)
    dst.copy_from(src)
    np.testing.assert_array_equal(a, b)
    ref = dst.as_ref()
    dst.as_mut_slice()[1] = 9
    assert ref.as_slice()[1] == b[0, 1] == 9
    assert src.shape == (2, 3)


@pytest.mark.parametrize("shape", [(), (2, 0)])
def test_buffer_edge_shapes(shape):
    a = np.ones(shape)
    b = np.zeros_like(a)
    view = rv.BufferMut(b)
    view.copy_from(rv.BufferRef(a))
    assert view.shape == shape and view.is_empty() == (a.size == 0)
    np.testing.assert_array_equal(view.as_slice(), a.ravel())


def test_buffer_rejects_invalid_views():
    a = np.arange(6, dtype=np.float32)
    for array in [
        a[::2],
        np.ndarray((2,), dtype=np.float32, buffer=bytearray(9), offset=1),
        a.view(a.dtype.newbyteorder("S")),
        a.astype(np.complex64),
    ]:
        for cls in [rv.BufferRef, rv.BufferMut]:
            with pytest.raises((TypeError, ValueError)):
                cls(array)
    a.setflags(write=False)
    assert len(rv.BufferRef(a)) == 6
    with pytest.raises(ValueError):
        rv.BufferMut(a)


def test_buffer_rejects_incompatible_copies():
    a = np.arange(6, dtype=np.float32)
    for source in [a.astype(np.float64), a.copy().reshape(2, 3)]:
        with pytest.raises(ValueError):
            rv.BufferMut(a).copy_from(rv.BufferRef(source))
    with pytest.raises(ValueError, match="overlap"):
        rv.BufferMut(a[1:]).copy_from(rv.BufferRef(a[:-1]))
    np.testing.assert_array_equal(a, np.arange(6))


def test_tensor_buffer_lifetime():
    t = rv.Tensor([1.0, 2.0, 3.0, 4.0])
    src = rv.BufferRef(t)
    other = rv.BufferRef(t.reshape((2, 2)))
    assert other.shape == (2, 2)
    assert np.shares_memory(src.as_slice(), other.as_slice())
    del t, src
    np.testing.assert_array_equal(other.as_slice(), [1, 2, 3, 4])


def test_cpu_slice_preserves_backing_and_logical_layout():
    base = rv.Tensor.from_numpy(np.arange(6, dtype=np.int32).reshape(2, 3))
    view = base[:, 1:].t()
    data = view.cpu_slice()
    assert not data.flags.writeable
    assert np.shares_memory(data, base.numpy())
    assert view.with_cpu_slice(
        lambda values, tensor: (values[tensor.storage_offset], tensor.shape, tensor.strides)
    ) == (1, (2, 2), (1, 3))
    del view, base
    np.testing.assert_array_equal(data, np.arange(6, dtype=np.int32))
    empty = rv.Tensor.zeros((0, 3), dtype="float64").cpu_slice()
    assert empty.shape == (0,) and empty.dtype == np.float64
