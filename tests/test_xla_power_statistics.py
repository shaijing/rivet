"""Shared StableHLO execution for integer exponents and joint statistics."""

import numpy as np
import pytest

import rivet as rv

T = rv.Tensor


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    if request.param == "cuda:0" and not rv.XlaClient.cuda_device_count():
        pytest.skip("requires a PJRT CUDA device")
    return request.param


def test_powi_and_statistics_use_one_lowering():
    names = ["powi"] + [
        op + suffix
        for op in ("var", "std")
        for suffix in (
            "",
            "_mean",
            "_keepdim",
            "_dims",
            "_mean_dims",
            "_with_correction",
        )
    ]
    for name in names:
        assert name not in T.vendor_ffi_registry()
        assert T.op_info(name)["vendor_kernel"] is None
        for dtype in ("int64", "float32"):
            for target in ("cpu", "cuda", "portable"):
                for eager in (True, False):
                    plan = rv.Primitive(name).lowering_plan(
                        target=target, dtype=dtype, eager=eager
                    )
                    assert plan == {"strategy": "decomposition", "ffi_target": None}


def check_graph(device, f, inputs, expected):
    program = rv.make_ir(f, inputs)
    text = program.stablehlo_ir()
    assert "custom_call" not in text
    client = rv.XlaClient.cpu() if device == "cpu" else rv.XlaClient.cuda(0)
    args = [t.to_device(device) for t in inputs]
    for results in (
        f(*args),
        rv.jit(f)(*args),
        client.compile_stablehlo(text)(*inputs),
    ):
        for actual, ref in zip(results, expected, strict=True):
            np.testing.assert_array_equal(actual.cpu().numpy(), ref)


def test_powi_wraps_high_exponent_bits(device):
    def f(x, y):
        return x.powi(y), x.powi(y + 1)

    bases = [0, 2, 3, -1, -7]
    powers = [0, 64, 127, 2**40 + 1]

    def expected(n):
        return [
            [(pow(x, y + n, 2**64) + 2**63) % 2**64 - 2**63 for y in powers]
            for x in bases
        ]

    check_graph(
        device,
        f,
        [T(bases, dtype="int64").reshape((-1, 1)), T(powers, dtype="int64")],
        [expected(0), expected(1)],
    )


def test_checked_powi_and_recovery(device):
    for base, exponent, invalid, reason in [
        ("int32", "int16", -2, "nonnegative"),
        ("float64", "int64", -(2**31) - 1, "signed 32-bit"),
        ("float32", "uint32", 2**31, "signed 32-bit"),
    ]:
        x = T([2, 3], dtype=base, device=device)
        y = T([1, invalid], dtype=exponent, device=device)
        with pytest.raises(ValueError, match=reason):
            x.powi(y)
        f = rv.jit(lambda a, b: a.powi(b))
        with pytest.raises(RuntimeError, match=reason):
            f(x, y)
        np.testing.assert_array_equal(f(x, y.ones_like()).cpu().numpy(), [2, 3])


def test_powi_parity_and_underflow(device):
    for dtype, exponent in [("float64", -1074), ("float32", -149), ("float16", -24)]:
        x = T([-1, -2, 2], dtype=dtype, device=device)
        n = T([16777217, -3, exponent], dtype="int32", device=device)
        actual = x.powi(n).cpu().numpy()
        np.testing.assert_array_equal(actual, [-1, -0.125, 2.0**exponent])


def test_joint_integer_statistics(device):
    n = 2**63 - 1
    x = T([[n - 2, n - 1, n], [-n - 1, -n, -n + 1]], dtype="int64")

    def f(t):
        return (
            *t.var_mean(-1),
            *t.std_mean(-1, keepdim=True),
            t.var(1, correction=0),
            t.std(1, correction=0),
        )

    check_graph(
        device,
        f,
        [x],
        [[1, 1], [n - 1, -n], [[1], [1]], [[n - 1], [-n]], [0, 0], [0, 0]],
    )


def test_shifted_statistics(device):
    x = T([[2.0**52, 2.0**52 + 1], [np.inf, 0.0]], dtype="float64")

    def f(t):
        return *t.var_mean(1), t.std(1, correction=0)

    check_graph(device, f, [x], [[0.5, np.nan], [2.0**52, np.inf], [0.5, np.nan]])


def test_halfway_underflow_and_opposite_extremes(device):
    x = T([2.0, -2.0, 2.0, -2.0], dtype="float64", device=device)
    exponents = T([-1075, -1075, -1074, -1074], dtype="int32", device=device)
    tiny = np.nextafter(0.0, 1.0)
    result = x.powi(exponents).cpu().numpy()
    np.testing.assert_array_equal(
        result.view(np.uint64), np.array([0.0, -0.0, tiny, tiny]).view(np.uint64)
    )
    values = T([1e308, -1e308], dtype="float64", device=device)
    variance, mean = values.var_mean()
    assert mean.cpu().item() == 0
    assert variance.cpu().item() == np.inf


def test_power_variance_transforms(device):
    x = T([1.0, 2.0, 3.0], device=device)
    u = x.ones_like()
    powers = T([2, 2, 2], dtype="int32", device=device)

    def variance(t):
        return t.powi(powers).var()

    for f in (variance, rv.jit(variance)):
        np.testing.assert_allclose(f(x).cpu().item(), 49 / 3)
        np.testing.assert_allclose(rv.jvp(f, x, u)[1].cpu().item(), 16.0)
        grad = rv.vjp(f, x)[1](T(1.0, device=device))
        np.testing.assert_allclose(grad.cpu().numpy(), [-22 / 3, -8 / 3, 26])
        first, second = rv.jet(f, x, [u, None])[1]
        np.testing.assert_allclose(
            [first.cpu().item(), second.cpu().item()], [16.0, 8.0]
        )
