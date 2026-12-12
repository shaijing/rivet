import math

import numpy as np
import pytest

from rivet import Tensor


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
@pytest.mark.parametrize("axis", [0, 1, -1])
def test_probabilities_on_strided_lanes(dtype, axis):
    data = np.array([[1000.0, 0, -1000.0], [1000, 0, -1000], [3, 2, 1], [5, 6, 7]])
    x = Tensor.from_numpy(data).astype(dtype).transpose(0, 1)[..., None]
    a = x.astype("float64").numpy()
    centered = a - a.max(axis=axis, keepdims=True)
    log_p = centered - np.log(np.exp(centered).sum(axis=axis, keepdims=True))
    tol = {"float16": 1e-3, "bfloat16": 5e-3, "float32": 2e-6, "float64": 1e-14}[dtype]
    for p, expected in [(x.log_softmax(axis), log_p), (x.softmax(axis), np.exp(log_p))]:
        assert p.dtype == dtype and p.is_contiguous() and not p.same_storage(x)
        np.testing.assert_allclose(
            p.astype("float64").numpy(), expected, rtol=tol, atol=tol
        )


def test_mask_and_nonfinite_probabilities():
    x = Tensor([[np.inf, 2.0, np.inf], [-np.inf] * 3, [np.nan, 1.0, 2.0]])
    expected = np.array([[0.5, 0, 0.5], [1 / 3] * 3, [np.nan] * 3])
    np.testing.assert_allclose(x.softmax().numpy(), expected)
    with np.errstate(divide="ignore"):
        np.testing.assert_allclose(x.log_softmax().numpy(), np.log(expected))
    mask = Tensor([[7, 0, 1], [0, 0, 1], [0, 0, 0]], dtype="uint8")
    np.testing.assert_array_equal(
        x.masked_softmax(mask).numpy(), [[0.5, 0, 0.5], [0, 0, 1], [0, 0, 0]]
    )
    mask = Tensor([3, 0, 0], dtype="uint8")
    np.testing.assert_array_equal(
        x.masked_softmax(mask).numpy(), [[1, 0, 0], [1, 0, 0], [np.nan, 0, 0]]
    )
    x = Tensor.arange(24, dtype="float32").reshape((2, 3, 4))[:, 1:, :]
    mask = Tensor([[0, 1], [1, 0], [1, 0], [0, 1]], dtype="uint8").t()
    np.testing.assert_array_equal(
        x.masked_softmax(mask, -2).numpy(), np.broadcast_to(mask.numpy(), x.shape)
    )
    assert x[..., :0].softmax().shape == (2, 2, 0)
    with pytest.raises(ValueError):
        x.masked_softmax(x)
    with pytest.raises(ValueError):
        x.masked_softmax(Tensor.ones((2, 3), dtype="uint8"))
    with pytest.raises(ValueError):
        Tensor(3.0).softmax()


def test_activations_and_extreme_values():
    data = np.array(
        [-np.inf, -1000.0, -10.0, -1.0, 0.0, 1.0, 10.0, 1000.0, np.inf, np.nan]
    )
    x = Tensor.from_numpy(data)
    with np.errstate(invalid="ignore"):
        np.testing.assert_allclose(x.softplus().numpy(), np.logaddexp(0, data))
        np.testing.assert_allclose(x.sigmoid().numpy(), np.exp(-np.logaddexp(0, -data)))
    np.testing.assert_allclose(x.relu().numpy(), np.maximum(data, 0))
    np.testing.assert_allclose(
        x.leaky_relu(0.25).numpy(), np.where(data < 0, data * 0.25, data)
    )
    a = data[1:-2]
    for op, expected in [
        ("gelu", 0.5 * a * (1 + np.tanh(np.sqrt(2 / np.pi) * (a + 0.044715 * a**3)))),
        ("gelu_erf", [0.5 * v * math.erfc(-v / math.sqrt(2)) for v in a]),
        ("silu", a * np.exp(-np.logaddexp(0, -a))),
    ]:
        y = getattr(x, op)().numpy()
        np.testing.assert_allclose(y[1:-2], expected, rtol=1e-12)
        assert y[0] == 0 and y[-2] == np.inf and np.isnan(y[-1])
    np.testing.assert_array_equal(Tensor([-3, 0, 4]).relu().numpy(), [0, 0, 4])


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
def test_elementary_and_binary_functions(dtype):
    data = np.array([[0.0, 0.5, -0.5, -0.0], [2.0, -2.0, 1.0, -1.0]])
    x = Tensor.from_numpy(data).astype(dtype).t()
    tol = {"float16": 1e-3, "bfloat16": 5e-3, "float32": 1e-6, "float64": 1e-13}[dtype]
    with np.errstate(all="ignore"):
        for name in [
            "sin",
            "cos",
            "tan",
            "asin",
            "acos",
            "atan",
            "sinh",
            "cosh",
            "tanh",
            "asinh",
            "acosh",
            "atanh",
            "deg2rad",
            "rad2deg",
            "erf",
        ]:
            op = np.vectorize(math.erf) if name == "erf" else getattr(np, name)
            np.testing.assert_allclose(
                getattr(x, name)().astype("float64").numpy(),
                op(data.T),
                rtol=tol,
                atol=tol,
            )
        y = Tensor([1.0, -2.0]).astype(dtype)
        for name in ["atan2", "hypot"]:
            op = getattr(np, name)
            np.testing.assert_allclose(
                getattr(x, name)(y).astype("float64").numpy(),
                op(data.T, [1, -2]),
                rtol=tol,
            )
            np.testing.assert_allclose(
                getattr(x, name)(-1).astype("float64").numpy(), op(data.T, -1), rtol=tol
            )
    assert Tensor(3e300).hypot(4e300).item() == pytest.approx(5e300)


@pytest.mark.parametrize(
    "dtype",
    ["uint8", "uint32", "int16", "int32", "int64", "float16", "float32", "float64"],
)
def test_remainder_fmod_and_floor_divide(dtype):
    data = np.array(
        [0, 1, 7, 255] if dtype.startswith("uint") else [-7, 0, 7, 15], dtype=dtype
    )
    divisors = np.array([3, 4] if dtype.startswith("uint") else [3, -3], dtype=dtype)
    x = Tensor.from_numpy(data)[:, None]
    y = Tensor.from_numpy(divisors)
    for name in ["remainder", "fmod", "floor_divide"]:
        op = getattr(np, name)
        expected = op(data[:, None], divisors)
        np.testing.assert_array_equal(getattr(x, name)(y).numpy(), expected)
        np.testing.assert_array_equal(getattr(x, name)(3).numpy(), op(data[:, None], 3))
        if x.dtype.startswith("float"):
            with np.errstate(all="ignore"):
                np.testing.assert_array_equal(
                    getattr(x, name)(0).numpy(), op(data[:, None], 0)
                )
        else:
            with pytest.raises(ZeroDivisionError):
                getattr(x, name)(0)
    np.testing.assert_array_equal(
        (x % y).numpy(), np.remainder(data[:, None], divisors)
    )
    np.testing.assert_array_equal(
        (x // y).numpy(), np.floor_divide(data[:, None], divisors)
    )


@pytest.mark.parametrize("dtype", ["uint8", "uint32", "int16", "int32", "int64"])
def test_bitwise_and_powers(dtype):
    data = np.array(
        [3, 254, 1] if dtype.startswith("uint") else [3, -7, -1], dtype=dtype
    )
    x = Tensor.from_numpy(data)
    rhs = np.array([1, 3, 0], dtype=dtype)
    y = Tensor.from_numpy(rhs)
    for op in ["and", "or", "xor", "left_shift", "right_shift"]:
        name = "bitwise_" + op
        np_op = getattr(np, name if op in ("and", "or", "xor") else op)
        np.testing.assert_array_equal(getattr(x, name)(y).numpy(), np_op(data, rhs))
        np.testing.assert_array_equal(getattr(x, name)(2).numpy(), np_op(data, 2))
    for result, expected in [
        (x & y, data & rhs),
        (x | y, data | rhs),
        (x ^ y, data ^ rhs),
        (x << 2, data << 2),
        (x >> y, data >> rhs),
        (~x, ~data),
        (x.powi(y), data**rhs),
    ]:
        np.testing.assert_array_equal(result.numpy(), expected)
    with pytest.raises(ValueError):
        x.bitwise_left_shift(data.itemsize * 8)
    with pytest.raises((ValueError, OverflowError)):
        x.bitwise_right_shift(-1)
    with pytest.raises(ValueError):
        x.powi(Tensor([-1, 1, 2], dtype="int64"))


def test_signed_integer_exponents_with_float_bases():
    x = Tensor([[-2.0], [1.0]])
    powers = Tensor([-(2**31), -3, 0, 5], dtype="int32")
    np.testing.assert_array_equal(
        x.powi(powers).numpy(), [[0, -0.125, 1, -32], [1] * 4]
    )
    assert x[0, 0].powi(-2).item() == 0.25
    with pytest.raises(ValueError):
        x.powi(2**31)
    with pytest.raises(ValueError):
        Tensor([2]).powi(-1)


def test_nonfinite_remainders_and_signed_zero():
    data = np.array([np.inf, -np.inf, 0.0, -0.0, 1.0, -1.0, 0.1, -0.1, np.nan])
    x = Tensor.from_numpy(data)
    with np.errstate(all="ignore"):
        for name in ("floor_divide", "fmod", "remainder"):
            actual = getattr(x[:, None], name)(x).numpy()
            expected = getattr(np, name)(data[:, None], data)
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(
                np.signbit(actual[expected == 0]), np.signbit(expected[expected == 0])
            )
