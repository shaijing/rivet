import numpy as np
import pytest

from rivet import Tensor


def test_boolean_interchange_and_batched_copy():
    a = np.array([0, 2, 255, 0, 1], dtype="uint8").view(bool)[::-1]
    t = Tensor.from_numpy(a)
    assert t.dtype == "uint8"
    np.testing.assert_array_equal(np.from_dlpack(t), [1, 0, 1, 1, 0])
    x = Tensor([0.0, -3.0, np.nan])
    np.testing.assert_array_equal(x.to_mask().numpy(), [0, 1, 1])
    assert x.supports("quantize") and t.supports("dequantize")
    assert not t.supports("quantize") and not t.supports("conv2d")
    assert x.supports("fft") and not x.supports("fft", "float16")
    assert Tensor.copy_many_to([]) == []
    y, z = Tensor.copy_many_to([t[::2], t[::2]])
    assert not y.same_storage(z) and not y.same_storage(t)
    np.testing.assert_array_equal(y.numpy(), [1, 1, 0])


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
def test_channel_quantization(dtype):
    t = Tensor([[0, -255, 0], [510, 0, 0]], dtype=dtype).transpose(0, 1)
    q, s, z = t.quantize_dynamic(-1)
    np.testing.assert_array_equal(s.numpy(), [1, 2])
    np.testing.assert_array_equal(z.numpy(), [255, 0])
    np.testing.assert_array_equal(t.quantize(s, z, axis=1).numpy(), q.numpy())
    r = q.dequantize(s, z, axis=-1, dtype=dtype)
    assert r.dtype == dtype
    np.testing.assert_array_equal(
        r.astype("float32").numpy(), t.astype("float32").numpy()
    )
    np.testing.assert_array_equal(
        t.quantize(s, axis=1).numpy(), [[0, 255], [0, 0], [0, 0]]
    )


def test_affine_parameters_and_empty_groups():
    t = Tensor([-2.0, -0.25, 0.75, 200.0])
    q = t.quantize(0.5, 3)
    np.testing.assert_array_equal(q.numpy(), [0, 3, 5, 255])
    np.testing.assert_array_equal(q.dequantize(0.5, 3).numpy(), [-1.5, 0, 1, 126])
    for scale in [0, -1, np.inf, np.nan]:
        with pytest.raises(ValueError):
            t.quantize(scale)
    for zero in [-1, 256]:
        with pytest.raises(ValueError):
            t.quantize(1, zero)
    with pytest.raises(ValueError):
        Tensor([np.nan]).quantize_dynamic()
    for axis in [None, 0, 1]:
        q, s, z = Tensor.zeros((3, 0)).quantize_dynamic(axis)
        assert s.shape == z.shape == {None: (), 0: (3,), 1: (0,)}[axis]
        assert (s.numpy() == 1).all() and (z.numpy() == 0).all()
        assert q.dequantize(s, z, axis=axis).shape == (3, 0)


@pytest.mark.parametrize(
    "dtype", ["u1", ">u4", ">i2", "<i4", ">i8", ">f2", "<f4", ">f8", "bool"]
)
def test_npy_endian_fortran_and_owned_mapping(tmp_path, dtype):
    path = tmp_path / "x.npy"
    a = np.asfortranarray(np.arange(20).reshape(4, 5).astype(dtype))
    np.save(path, a)
    x = Tensor.from_npy_bytes(path.read_bytes())
    np.testing.assert_array_equal(x.numpy(), a)
    x.transpose(0, 1)[1::2].write_npy(path)
    mapped = np.load(path, mmap_mode="r")
    expected = a.T[1::2]
    np.testing.assert_array_equal(mapped, expected)
    owned = Tensor.from_numpy(mapped)
    disk = Tensor.read_npy(path)
    del mapped
    path.unlink()
    for t in [owned, disk]:
        np.testing.assert_array_equal(t.numpy(), expected)


@pytest.mark.parametrize("compressed", [True, False])
def test_numpy_archives(tmp_path, compressed):
    path = tmp_path / "batch.npz"
    x = Tensor.from_numpy(np.arange(12, dtype="f").reshape(3, 4))
    entries = {"slice": x[1:], "empty": x[:0], "scalar": x[1, 1]}
    Tensor.write_npz(path, entries, compressed=compressed)
    with np.load(path) as data:
        for key, t in entries.items():
            np.testing.assert_array_equal(data[key], t.numpy())
    np.savez_compressed(path, **{k: v.numpy() for k, v in entries.items()})
    restored = Tensor.read_npz(path)
    for key, t in entries.items():
        np.testing.assert_array_equal(restored[key].numpy(), t.numpy())
    with pytest.raises(ValueError):
        Tensor.write_npz(path, {"../bad": x})
    assert Tensor.read_npz(path).keys() == entries.keys()
    with pytest.raises(ValueError):
        Tensor.from_npy_bytes(b"\x93NUMPY\x01")
    np.save(tmp_path / "object.npy", np.array([{}], dtype=object))
    with pytest.raises(ValueError):
        Tensor.read_npy(tmp_path / "object.npy")


def test_safetensors_cache(tmp_path):
    path = tmp_path / "cache.safetensors"
    x = Tensor([[0, 255], [510, 0]], dtype="bfloat16").transpose(0, 1)
    q, s, z = x.quantize_dynamic(0)
    Tensor.write_safetensors(path, {"x": x, "q": q, "s": s, "z": z})
    data = Tensor.from_safetensors_bytes(path.read_bytes())
    assert data["x"].dtype == "bfloat16"
    decoded = data["q"].dequantize(data["s"], data["z"], axis=0)
    np.testing.assert_array_equal(decoded.numpy(), data["x"].astype("float32").numpy())
    with pytest.raises(ValueError):
        x.write_npy(path)
    assert Tensor.read_safetensors(path)["x"].dtype == "bfloat16"


def test_safetensors_external(tmp_path):
    st = pytest.importorskip("safetensors.numpy")
    path = tmp_path / "cache.safetensors"
    x = Tensor.from_numpy(np.arange(12, dtype="f2").reshape(3, 4))[1:, ::2]
    Tensor.write_safetensors(path, {"x": x})
    np.testing.assert_array_equal(st.load_file(path)["x"], x.numpy())
    st.save_file({"mask": np.array([True, False])}, path)
    np.testing.assert_array_equal(Tensor.read_safetensors(path)["mask"].numpy(), [1, 0])


def test_host_buffer_ownership_and_views():
    from rivet import HostBuffer

    x = Tensor([[1, 2, 3], [4, 5, 6]], dtype="int64")
    buffer = x.host_buffer()
    assert isinstance(buffer, HostBuffer)
    assert len(buffer) == 6 and buffer.nbytes == 48
    assert buffer.alignment == 64 and buffer.dtype == "int64"
    assert buffer.to_tensor((3, 2)).same_storage(x)
    with pytest.raises(ValueError):
        buffer.to_tensor((3,))
    for view in (x[1], x.t(), x[:, ::2], x[:0]):
        packed = view.host_buffer()
        assert len(packed) == view.size
        result = packed.to_tensor(view.shape)
        assert not result.same_storage(x)
        np.testing.assert_array_equal(result.numpy(), view.numpy())
    del view, x
    np.testing.assert_array_equal(buffer.to_tensor((6,)).numpy(), np.arange(1, 7))
