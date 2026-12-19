"""Integer StableHLO semantics and the private runtime status ABI."""

import numpy as np
import pytest

import rivet as rv

T = rv.Tensor
I64 = np.iinfo(np.int64)


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    if request.param == "cuda:0" and not rv.XlaClient.cuda_device_count():
        pytest.skip("requires a PJRT CUDA device")
    return request.param


def test_integer_registration():
    names = [
        "div",
        "div_scalar",
        "broadcast_div",
        "rdiv_scalar",
        "fmod",
        "fmod_scalar",
        "floor_divide",
        "floor_divide_scalar",
        "remainder",
        "remainder_scalar",
        "mean",
        "mean_all",
        "mean_dims",
        "mean_keepdim",
        "nan_mean",
        "masked_mean",
        "round_to",
        "affine",
        "is_close",
    ]
    for name in names:
        info = T.op_info(name)
        assert info["vendor_kernel"] is None
        assert info["vendor_ffi_target"] is None
        for target in ("cpu", "cuda", "portable"):
            assert rv.Primitive(name).lowering_strategy(
                dtype="int64", target=target
            ) in {"stablehlo", "decomposition"}


def test_checked_export_and_status_order(device):
    def checked(x, y):
        return x.div(y), x.round_to(-1), x.fmod(y)

    x = T([15, 25], dtype="int16")
    y = T([2, 3], dtype="int16")
    graph = rv.make_ir(checked, [x, y])
    text = graph.stablehlo_ir(target="portable")
    assert "custom_call" not in text
    assert "stablehlo.divide" in text and "stablehlo.remainder" in text
    assert text.split("func.func @main")[1].split("{")[0].count("tensor<i32>") == 1
    client = rv.XlaClient.cpu() if device == "cpu" else rv.XlaClient.cuda(0)
    exe = client.compile_stablehlo(text)
    assert exe.has_runtime_checks and len(exe.outputs) == 3
    bad = T([32767, 0], dtype="int16")
    with pytest.raises(RuntimeError, match="division by zero"):
        exe(bad, y.zeros_like())
    with pytest.raises(RuntimeError, match="rounded value"):
        exe(bad, y)
    for value, expected in zip(exe(x, y), ([7, 8], [20, 20], [1, 1]), strict=True):
        np.testing.assert_array_equal(value.numpy(), expected)
    unchecked = client.compile_stablehlo(rv.make_ir(lambda a: a + a, x).stablehlo_ir())
    assert not unchecked.has_runtime_checks


def test_signed_extremes(device):
    a = T([I64.min, -7, -7, 7, 7], dtype="int64", device=device)
    b = T([-1, 3, -3, 3, -3], dtype="int64", device=device)

    def operations(x, y):
        return x.div(y), x.floor_divide(y), x.remainder(y), x.fmod(y)

    expected = (
        [I64.min, -2, 2, 2, -2],
        [I64.min, -3, 2, 2, -3],
        [0, 2, -1, 1, -2],
        [0, -1, -1, 1, 1],
    )
    for f in (operations, rv.jit(operations)):
        for value, ref in zip(f(a, b), expected, strict=True):
            np.testing.assert_array_equal(value.cpu().numpy(), ref)
    with pytest.raises(ZeroDivisionError):
        a.div(b.zeros_like())


def trunc_mean(row):
    total = sum(map(int, row))
    return (1 if total >= 0 else -1) * (abs(total) // max(len(row), 1))


def test_exact_integer_mean(device):
    rng = np.random.default_rng(23)
    data = rng.integers(I64.min, I64.max, (64, 7), dtype=np.int64)
    data[0] = I64.max
    data[1] = I64.min
    data[2] = [I64.max, I64.min, 1, -1, 2, -3, 5]
    mask = rng.integers(0, 2, data.shape, dtype=np.uint8)
    mask[0] = 0
    x = T.from_numpy(data).to_device(device)
    m = T.from_numpy(mask).to_device(device)

    def means(a, valid):
        return a.mean(-1), a.nan_mean(-1), a.masked_mean(valid, -1), a.mean((0, 1))

    ref = [trunc_mean(row) for row in data]
    selected = [
        trunc_mean(row[flags != 0]) for row, flags in zip(data, mask, strict=True)
    ]
    for f in (means, rv.jit(means)):
        for actual, expected in zip(
            f(x, m), (ref, ref, selected, trunc_mean(data.flat)), strict=True
        ):
            np.testing.assert_array_equal(actual.cpu().numpy(), expected)


def test_integer_round_and_close(device):
    x = T([15, 25, -15, -25, 2**53 + 3], dtype="int64", device=device)
    np.testing.assert_array_equal(
        x.round_to(-1).cpu().numpy(), [20, 20, -20, -20, 9007199254741000]
    )
    edges = T([I64.max, I64.min, I64.max], dtype="int64", device=device)
    other = T([I64.max - 1, I64.max, I64.min], dtype="int64", device=device)
    for tol, ref in [
        (0, [0, 0, 0]),
        (1, [1, 0, 0]),
        (2**63, [1, 0, 0]),
        (2**64, [1, 1, 1]),
    ]:
        np.testing.assert_array_equal(
            edges.is_close(other, 0.0, float(tol)).cpu().numpy(), ref
        )
    with pytest.raises((ValueError, OverflowError), match="rounded value"):
        edges.round_to(-19)
    np.testing.assert_array_equal(edges.round_to(-20).cpu().numpy(), [0, 0, 0])


@pytest.mark.parametrize("dtype", ["uint8", "uint32", "int16", "int32", "int64"])
def test_portable_integer_graph_on_both_backends(device, dtype):
    def graph(x, y, z, mask):
        return (
            x.div(y),
            x.div_scalar(3),
            x / z,
            x.rdiv_scalar(90),
            x.fmod(y),
            x.fmod_scalar(3),
            x.remainder(y),
            x.remainder_scalar(3),
            x.floor_divide(y),
            x.floor_divide_scalar(3),
            x.affine(2.5, 1.0),
            x.round_to(-1),
            x.is_close(y, 0.0, 8.0),
            x.mean(1),
            x.mean(),
            x.mean(1, keepdim=True),
            x.mean((0, 1)),
            x.masked_mean(mask, 1),
            x.nan_mean(1),
        )

    args = (
        T([[15, 10], [20, 25]], dtype=dtype),
        T([[5, 2], [3, 4]], dtype=dtype),
        T([3, 5], dtype=dtype),
        T([1, 0], dtype="uint8"),
    )
    expected = (
        [[3, 5], [6, 6]],
        [[5, 3], [6, 8]],
        [[5, 2], [6, 5]],
        [[6, 9], [4, 3]],
        [[0, 0], [2, 1]],
        [[0, 1], [2, 1]],
        [[0, 0], [2, 1]],
        [[0, 1], [2, 1]],
        [[3, 5], [6, 6]],
        [[5, 3], [6, 8]],
        [[31, 21], [41, 51]],
        [[20, 10], [20, 20]],
        [[0, 1], [0, 0]],
        [12, 22],
        17,
        [[12], [22]],
        17,
        [15, 20],
        [12, 22],
    )
    program = rv.make_ir(graph, args)
    module = program.stablehlo_ir(target="portable")
    assert "custom_call" not in module
    client = rv.XlaClient.cpu() if device == "cpu" else rv.XlaClient.cuda(0)
    execute = client.compile_stablehlo(module)
    inputs = [a.to_device(device) for a in args]
    for outputs in (execute(*args), graph(*inputs), rv.jit(graph)(*inputs)):
        for value, ref in zip(outputs, expected, strict=True):
            np.testing.assert_array_equal(value.cpu().numpy(), ref)


def test_proven_nonzero_divisor_skips_readback():
    x = T([1, -3], dtype="int32")
    client = rv.XlaClient.cpu()
    exe = client.compile(rv.make_ir(lambda a: a.div_scalar(-1), x))
    assert not exe.has_runtime_checks
    np.testing.assert_array_equal(exe(x).numpy(), [-1, 3])
    zero = client.compile(rv.make_ir(lambda a: a.div_scalar(0), x))
    assert zero.has_runtime_checks
    with pytest.raises(RuntimeError, match="division by zero"):
        zero(x)


def test_mean_affine_div_transforms(device):
    x = T([1.0, 3.0, 5.0], device=device)
    u = T([1.0, 2.0, 3.0], device=device)
    v = T([3.0, 6.0, 9.0], device=device)

    def f(t):
        return t.affine(3.0, 1.0).div_scalar(2.0).mean()

    for fn in (f, rv.jit(f)):
        assert fn(x).cpu().item() == 5
        assert rv.jvp(fn, x, u)[1].cpu().item() == 3
        dx = rv.vjp(fn, x)[1](T(2.0, device=device))
        np.testing.assert_allclose(dx.cpu().numpy(), [1.0, 1.0, 1.0])
        first, second = rv.jet(fn, x, [u, v])[1]
        assert first.cpu().item() == 3
        assert second.cpu().item() == 9


def test_donated_checked_buffers(device):
    client = rv.XlaClient.cpu() if device == "cpu" else rv.XlaClient.cuda(0)
    step = client.jit(lambda a, b: a.floor_divide(b))
    x = T([11, -11], dtype="int32")
    y = T([2, 2], dtype="int32")
    with pytest.raises(RuntimeError, match="division by zero"):
        step.run_buffers(client.put(x), client.put(y.zeros_like()), donate_argnums=(0,))
    source = client.put(x)
    result = step.run_buffers(source, client.put(y), donate_argnums=(0,))
    assert source.is_donated()
    np.testing.assert_array_equal(result.to_tensor().numpy(), [5, -6])


def test_zero_and_scalar_checks(device):
    zero = T([0], dtype="int32", device=device)
    for name in ("div", "floor_divide", "remainder", "fmod"):
        with pytest.raises(ZeroDivisionError):
            getattr(zero, name)(zero)
    with pytest.raises(ZeroDivisionError):
        zero.rdiv_scalar(1)
    empty = T.zeros((0, 3), dtype="int32", device=device)
    assert empty.div_scalar(0).shape == (0, 3)
    with pytest.raises(OverflowError):
        T([255], dtype="uint8", device=device).round_to(-1)
