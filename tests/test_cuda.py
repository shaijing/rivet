import numpy as np
import pytest

from rivet import Tensor, cuda

INTEGERS = ("uint8", "uint32", "int16", "int32", "int64")
FLOATS = ("float16", "bfloat16", "float32", "float64")
DTYPES = INTEGERS + FLOATS


def test_cuda_device_selection():
    assert cuda.is_available() == (cuda.device_count() > 0)
    with pytest.raises(RuntimeError, match="unavailable|without the cuda feature"):
        Tensor.ones((2, 3)).cuda(cuda.device_count())


@pytest.mark.skipif(not cuda.is_available(), reason="requires CubeCL CUDA")
def test_cuda_resident_chain():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(39, 65)).astype(np.float32)
    y = rng.normal(size=(39, 17)).astype(np.float32)
    a = Tensor.from_numpy(x).t().cuda()
    b = Tensor.from_numpy(y).cuda(0)
    c = a @ b
    assert isinstance(c, Tensor)
    assert "cuda:0" in repr(c)
    assert (c.shape, c.device, c.dtype) == ((65, 17), "cuda:0", "float32")
    assert c.device_index == 0 and c.cpu().device_index is None
    got = ((c + c).sub(c) * c).cpu().numpy()
    np.testing.assert_allclose(got, (x.T @ y) ** 2, rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal((a / a).cpu().numpy(), np.ones_like(x.T))
    with pytest.raises(ValueError):
        a + b
    with pytest.raises(RuntimeError):
        b.matmul(a)
    with pytest.raises(ValueError):
        a + Tensor.ones(a.shape, dtype="float64", device="cuda")


@pytest.mark.skipif(not cuda.is_available(), reason="requires CubeCL CUDA")
def test_cuda_tensor_views_and_dispatch():
    host = np.arange(12, dtype=np.float32).reshape(3, 4)
    x = Tensor(host, device="cuda")
    y = x[:, 1:].t()
    assert x.same_storage(y)
    assert x.same_storage(x.to_device("cuda:0"))
    assert not x.same_storage(x.copy_to("cuda"))
    np.testing.assert_array_equal(y.contiguous().cpu().numpy(), host[:, 1:].T)
    bias = Tensor.ones((3,), device="cuda:0")
    np.testing.assert_array_equal((y + bias).cpu().numpy(), host[:, 1:].T + 1)
    assert set(Tensor.op_info("matmul", device="cuda")["supported_dtypes"]) == set(FLOATS)
    assert not x.supports("svd")
    for op, inputs, options, device in [
        ("add", [x, x], {}, "cuda:0"),
        ("matmul", [x, x.t()], {}, "cuda:0"),
        ("to_device", [x], {"device": "cpu"}, "cpu"),
        ("copy_to", [x.cpu()], {"device": "cuda"}, "cuda:0"),
        ("zeros", [], {"device": "cuda", "shape": (2, 3), "dtype": "float32"}, "cuda:0"),
        ("ones_like", [x], {}, "cuda:0"),
    ]:
        result = Tensor.apply(op, inputs, **options)
        assert result.device == device
        assert Tensor.infer(op, inputs, **options)["tensors"] == [result.spec()]
    with pytest.raises((ValueError, RuntimeError)):
        x + x.cpu()
    with pytest.raises(RuntimeError):
        x.numpy()
    with pytest.raises(ValueError):
        x.__dlpack_device__()


def as_numpy(x):
    host = x.cpu()
    # NumPy installations without a BF16 provider can still check exact values.
    if host.dtype == "bfloat16":
        host = host.astype("float32")
    return host.numpy()


@pytest.mark.skipif(not cuda.is_available(), reason="requires CubeCL CUDA")
@pytest.mark.parametrize("dtype", DTYPES)
def test_cuda_dtype_transfers_and_kernels(dtype):
    data = np.arange(1, 7).reshape(2, 3)
    x = Tensor(data, dtype=dtype, device="cuda")
    assert x.dtype == dtype
    assert x.storage_bytes == x.logical_bytes == Tensor(data, dtype=dtype).storage_bytes
    assert x.spec()["dtype"] == dtype
    assert x.supports("add") and x.supports("cast")
    assert x.supports("matmul") == (dtype in FLOATS)
    assert x.supports("div") == (dtype in FLOATS)
    y = Tensor.ones((3,), device="cuda", dtype=dtype)
    z = Tensor.zeros(x.shape, device="cuda", dtype=dtype)
    np.testing.assert_array_equal(as_numpy((x + y - y + z) * x), data**2)
    np.testing.assert_array_equal(as_numpy(x[:, 1:].t().copy()), data[:, 1:].T)
    assert x.astype(dtype).same_storage(x)
    if dtype in FLOATS:
        np.testing.assert_array_equal(as_numpy(x / y), data)
        np.testing.assert_array_equal(as_numpy(x @ x.t()), data @ data.T)
        empty = Tensor.zeros((2, 0), dtype=dtype, device="cuda")
        np.testing.assert_array_equal(as_numpy(empty @ empty.t()), np.zeros((2, 2)))
    else:
        limits = np.iinfo(dtype)
        edges = np.array([limits.min, limits.max], dtype=dtype)
        a = Tensor.from_numpy(edges).cuda()
        np.testing.assert_array_equal(as_numpy(a * a), edges * edges)
        np.testing.assert_array_equal(as_numpy(a + a), edges + edges)


@pytest.mark.skipif(not cuda.is_available(), reason="requires CubeCL CUDA")
@pytest.mark.parametrize("dtype", DTYPES)
def test_cuda_cast_matches_cpu(dtype):
    values = np.array([[np.nan, -np.inf, np.inf, -1.75], [0.0, 2.5, 256, 65536]])
    host = Tensor.from_numpy(values).astype(dtype)
    x = host.cuda().t()
    for target in DTYPES:
        result = Tensor.apply("cast", [x], dtype=target)
        assert result.device == x.device and result.dtype == target
        assert result.spec() == Tensor.infer("cast", [x], dtype=target)["tensors"][0]
        np.testing.assert_array_equal(as_numpy(result), as_numpy(host.t().astype(target)))


@pytest.mark.skipif(not cuda.is_available(), reason="requires CubeCL CUDA")
@pytest.mark.parametrize("dtype", DTYPES)
def test_cuda_point_reduce_and_join(dtype):
    data = np.arange(1, 7).reshape(2, 3)
    x = Tensor(data, dtype=dtype, device="cuda")
    for op, inputs, options, expected in [
        ("abs", [x], {}, data),
        ("lt", [x, x], {}, np.zeros_like(data)),
        ("sum_dims", [x], {"dims": [-1], "keepdim": True}, [[6], [15]]),
        ("argmax", [x], {"dim": 0}, [1, 1, 1]),
        ("cumsum", [x], {"dim": 1}, data.cumsum(1)),
        ("is_finite", [x], {}, np.ones_like(data)),
        ("stack", [x, x], {"dim": 1}, np.stack([data, data], axis=1)),
    ]:
        result = Tensor.apply(op, inputs, **options)
        assert result.device == x.device
        assert Tensor.infer(op, inputs, **options)["tensors"] == [result.spec()]
        np.testing.assert_array_equal(as_numpy(result), expected)
    if dtype in FLOATS:
        for op in ("softmax", "log_softmax"):
            result = Tensor.apply(op, [x], dim=-1)
            expected = Tensor.apply(op, [x.cpu()], dim=-1)
            np.testing.assert_allclose(as_numpy(result), as_numpy(expected), rtol=0.01)
