import numpy as np
import pytest

from rivet import Tensor, cuda

INTEGERS = ("uint8", "uint32", "int16", "int32", "int64")
FLOATS = ("float16", "bfloat16", "float32", "float64")
DTYPES = INTEGERS + FLOATS


def test_cuda_device_selection():
    assert cuda.is_available() == (cuda.device_count() > 0)
    with pytest.raises(RuntimeError):
        Tensor.ones((2, 3)).cuda(cuda.device_count())


@pytest.mark.skipif(not cuda.is_available(), reason="requires PJRT CUDA")
def test_cuda_resident_chain():
    rng = np.random.default_rng(7)
    x = rng.integers(1, 32, size=(39, 65)).astype(np.float32) / 16
    y = rng.integers(1, 32, size=(39, 17)).astype(np.float32) / 16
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
        a + Tensor.ones(a.shape, dtype="float64", device="cuda:0")


@pytest.mark.skipif(not cuda.is_available(), reason="requires PJRT CUDA")
def test_cuda_tensor_views_and_dispatch():
    host = np.arange(12, dtype=np.float32).reshape(3, 4)
    x = Tensor(host, device="cuda:0")
    y = x[:, 1:].t()
    assert x.same_storage(y)
    assert x.same_storage(x.to_device("cuda:0"))
    assert not x.same_storage(x.copy_to("cuda:0"))
    np.testing.assert_array_equal(y.contiguous().cpu().numpy(), host[:, 1:].T)
    bias = Tensor.ones((3,), device="cuda:0")
    np.testing.assert_array_equal((y + bias).cpu().numpy(), host[:, 1:].T + 1)
    assert set(Tensor.op_info("matmul", device="cuda:0")["supported_dtypes"]) == set(
        FLOATS
    )
    assert x.supports("svd")
    for op, inputs, options, device in [
        ("add", [x, x], {}, "cuda:0"),
        ("matmul", [x, x.t()], {}, "cuda:0"),
        ("to_device", [x], {"device": "cpu"}, "cpu"),
        ("copy_to", [x.cpu()], {"device": "cuda:0"}, "cuda:0"),
        (
            "zeros",
            [],
            {"device": "cuda:0", "shape": (2, 3), "dtype": "float32"},
            "cuda:0",
        ),
        ("ones_like", [x], {}, "cuda:0"),
    ]:
        result = (
            Tensor.zeros(**options)
            if op == "zeros"
            else getattr(inputs[0], op)(*inputs[1:], **options)
        )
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


@pytest.mark.skipif(not cuda.is_available(), reason="requires PJRT CUDA")
@pytest.mark.parametrize("dtype", DTYPES)
def test_cuda_dtype_transfers_and_kernels(dtype):
    data = np.arange(1, 7).reshape(2, 3)
    x = Tensor(data, dtype=dtype, device="cuda:0")
    assert x.dtype == dtype
    assert x.storage_bytes == x.logical_bytes == Tensor(data, dtype=dtype).storage_bytes
    assert x.spec()["dtype"] == dtype
    assert x.supports("add") and x.supports("cast")
    assert x.supports("matmul") == (dtype in FLOATS)
    assert x.supports("div") == (dtype in FLOATS)
    y = Tensor.ones((3,), device="cuda:0", dtype=dtype)
    z = Tensor.zeros(x.shape, device="cuda:0", dtype=dtype)
    np.testing.assert_array_equal(as_numpy((x + y - y + z) * x), data**2)
    np.testing.assert_array_equal(as_numpy(x[:, 1:].t().copy()), data[:, 1:].T)
    assert x.astype(dtype).same_storage(x)
    if dtype in FLOATS:
        np.testing.assert_array_equal(as_numpy(x / y), data)
        np.testing.assert_array_equal(as_numpy(x @ x.t()), data @ data.T)
        empty = Tensor.zeros((2, 0), dtype=dtype, device="cuda:0")
        np.testing.assert_array_equal(as_numpy(empty @ empty.t()), np.zeros((2, 2)))
    else:
        limits = np.iinfo(dtype)
        edges = np.array([limits.min, limits.max], dtype=dtype)
        a = Tensor.from_numpy(edges).cuda()
        np.testing.assert_array_equal(as_numpy(a * a), edges * edges)
        np.testing.assert_array_equal(as_numpy(a + a), edges + edges)


@pytest.mark.skipif(not cuda.is_available(), reason="requires PJRT CUDA")
@pytest.mark.parametrize("dtype", DTYPES)
def test_cuda_cast_matches_cpu(dtype):
    values = np.array([[np.nan, -np.inf, np.inf, -1.75], [0.0, 2.5, 256, 65536]])
    host = Tensor.from_numpy(values).astype(dtype)
    x = host.cuda().t()
    for target in DTYPES:
        result = x.astype(target)
        assert result.device == x.device and result.dtype == target
        assert result.spec() == Tensor.infer("cast", [x], dtype=target)["tensors"][0]
        np.testing.assert_array_equal(
            as_numpy(result), as_numpy(host.t().astype(target))
        )


@pytest.mark.skipif(not cuda.is_available(), reason="requires PJRT CUDA")
@pytest.mark.parametrize("dtype", DTYPES)
def test_cuda_point_reduce_and_join(dtype):
    data = np.arange(1, 7).reshape(2, 3)
    x = Tensor(data, dtype=dtype, device="cuda:0")
    for op, inputs, options, expected in [
        ("abs", [x], {}, data),
        ("lt", [x, x], {}, np.zeros_like(data)),
        ("sum_dims", [x], {"dims": [-1], "keepdim": True}, [[6], [15]]),
        ("argmax", [x], {"dim": 0}, [1, 1, 1]),
        ("cumsum", [x], {"dim": 1}, data.cumsum(1)),
        ("is_finite", [x], {}, np.ones_like(data)),
        ("stack", [x, x], {"dim": 1}, np.stack([data, data], axis=1)),
    ]:
        if op == "stack":
            result = Tensor.stack(inputs, **options)
        elif op == "sum_dims":
            result = x.sum(dim=-1, keepdim=True)
        else:
            result = getattr(x, op)(*inputs[1:], **options)
        assert result.device == x.device
        assert Tensor.infer(op, inputs, **options)["tensors"] == [result.spec()]
        np.testing.assert_array_equal(as_numpy(result), expected)
    if dtype in FLOATS:
        for op in ("softmax", "log_softmax"):
            result = getattr(x, op)(dim=-1)
            expected = getattr(x.cpu(), op)(dim=-1)
            np.testing.assert_allclose(as_numpy(result), as_numpy(expected), rtol=0.01)


@pytest.mark.skipif(not cuda.is_available(), reason="requires PJRT CUDA")
@pytest.mark.parametrize("dtype", DTYPES)
def test_cuda_sampling(dtype):
    from rivet import Generator

    g = Generator(137)
    if dtype in FLOATS:
        for name in ("rand", "randn"):
            g = Generator(137)
            x = getattr(Tensor, name)((513,), dtype=dtype, device="cuda:0", generator=g)
            assert x.device == "cuda:0" and x.dtype == dtype
            values = as_numpy(x)
            assert np.isfinite(values).all()
            if name == "rand":
                assert np.all((0 <= values) & (values < 1))
            else:
                assert 0.8 < values.std() < 1.2
            replay = Generator(137)
            y = getattr(Tensor, name)(
                (513,), dtype=dtype, device="cuda:0", generator=replay
            )
            np.testing.assert_array_equal(as_numpy(y), values)
            assert replay.state == g.state
            np.testing.assert_array_equal(
                as_numpy(getattr(x, name + "_like")(seed=137)), values
            )
    else:
        x = Tensor.randint(1, 7, (513,), dtype=dtype, device="cuda:0", generator=g)
        assert x.device == "cuda:0" and x.dtype == dtype
        assert set(as_numpy(x)) == set(range(1, 7))
    w = Tensor([[1, 0], [0, 2], [3, 0]], dtype=dtype, device="cuda:0").t()
    draws = as_numpy(w.multinomial(4096, True, seed=13))
    assert np.all(draws[1] == 1)
    assert np.mean(draws[0] == 2) == pytest.approx(0.75, abs=0.035)
    assert set(as_numpy(w[0].multinomial(2, seed=42))) == {0, 2}
    assert w.categorical(seed=1).device == "cuda:0"


@pytest.mark.skipif(not cuda.is_available(), reason="requires PJRT CUDA")
def test_cuda_sampling_state():
    from rivet import Generator

    g = Generator(24)
    for bad in [0.0, -1.0, np.inf, np.nan]:
        with pytest.raises(ValueError):
            Tensor([[1.0, 1.0], [0.0, bad]], device="cuda:0").categorical(generator=g)
        assert g.state == 24
    Tensor.randperm(0, device="cuda:0", generator=g)
    assert g.state == 24
    p = Tensor.randperm(257, device="cuda:0", generator=g)
    np.testing.assert_array_equal(np.sort(as_numpy(p)), np.arange(257))
    args = {"device": "cuda:0", "generator": Generator(24)}
    pieces = [Tensor.randint(-(2**63), 2**63, (n,), **args) for n in (5, 12)]
    whole = Tensor.randint(-(2**63), 2**63, (17,), device="cuda:0", seed=24)
    np.testing.assert_array_equal(
        np.concatenate(list(map(as_numpy, pieces))), as_numpy(whole)
    )

    # This width rejects about half of the initial random words.
    wide = Tensor.randint(-(2**63), 1, (4096,), device="cuda:0", seed=24)
    assert np.all(as_numpy(wide) <= 0)
    assert np.mean(as_numpy(wide) < -(2**62)) == pytest.approx(0.5, abs=0.035)
    exact = Tensor.randint(2**53 + 1, 2**53 + 2, (), device="cuda:0", seed=1)
    assert exact.cpu().item() == 2**53 + 1
