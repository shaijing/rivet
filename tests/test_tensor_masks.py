import numpy as np
import pytest

from rivet import Tensor

INT_DTYPES = ["uint8", "uint32", "int16", "int32", "int64"]
FLOAT_DTYPES = ["float16", "bfloat16", "float32", "float64"]


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_nonfinite_detection_and_replacement(dtype):
    data = np.array([[np.nan, 1, np.inf], [-np.inf, -0.0, 2]], dtype="float64")
    x = Tensor.from_numpy(data).astype(dtype).transpose(0, 1)
    assert x.contains_nan() and not x[1:].contains_nan()
    for actual, expected in (
        (x.is_finite(), np.isfinite(data.T)),
        (x.is_inf(), np.isinf(data.T)),
        (x.is_nan(), np.isnan(data.T)),
    ):
        assert actual.dtype == "uint8"
        np.testing.assert_array_equal(actual.numpy(), expected)
    clean = x.nan_to_num(nan=-3, posinf=4, neginf=-5)
    assert clean.dtype == dtype and not clean.same_storage(x)
    values = clean.astype("float64").numpy()
    assert np.signbit(values[0, 1])
    np.testing.assert_array_equal(
        values, np.nan_to_num(data.T, nan=-3, posinf=4, neginf=-5)
    )
    maximum = (
        float.fromhex("0x1.fep127") if dtype == "bfloat16" else np.finfo(dtype).max
    )
    assert x.nan_to_num().astype("float64").numpy()[2, 0] == maximum


@pytest.mark.parametrize("dtype", INT_DTYPES)
def test_integer_detection_is_exact(dtype):
    x = Tensor.ones((3, 4), dtype=dtype)
    assert x.nan_to_num().same_storage(x)
    assert x.is_finite().all().numpy() == 1
    assert x.is_inf().any().numpy() == 0
    assert x.is_nan().any().numpy() == 0
    assert not x.contains_nan()


def test_logical_broadcast_axes_and_empty_identities():
    a = np.array([[1, 0, 255]], dtype=np.uint8)
    b = np.array([[0], [3]], dtype=np.uint8)
    x, y = Tensor.from_numpy(a), Tensor.from_numpy(b)
    for op in ("logical_and", "logical_or", "logical_xor"):
        mask = getattr(x, op)(y)
        expected = getattr(np, op)(a, b)
        assert mask.dtype == "uint8"
        np.testing.assert_array_equal(mask.numpy(), expected)
        np.testing.assert_array_equal(mask.logical_not().numpy(), ~expected)
        for dim in [0, -1, None]:
            for keepdim in [True, False]:
                for fn in ["any", "all"]:
                    actual = getattr(mask, fn)(dim, keepdim=keepdim)
                    ref = getattr(np, fn)(expected, axis=dim, keepdims=keepdim)
                    np.testing.assert_array_equal(actual.numpy(), ref)
    empty = Tensor.zeros([2, 0], dtype="uint8")
    np.testing.assert_array_equal(empty.any(-1).numpy(), [0, 0])
    np.testing.assert_array_equal(empty.all(-1).numpy(), [1, 1])
    assert empty.all().numpy() == 1 and empty.any().numpy() == 0
    with pytest.raises(ValueError, match="dtype"):
        Tensor.ones((2, 3)).all()


@pytest.mark.parametrize("dtype", INT_DTYPES + FLOAT_DTYPES)
def test_compaction_and_coordinates(dtype):
    data = np.arange(48, dtype=np.int32).reshape(2, 4, 6) % 5
    x = Tensor.from_numpy(data).astype(dtype).transpose(0, 2)[1::2]
    array = data.transpose(2, 1, 0)[1::2]
    flags = np.array([[[0], [2], [0], [7]]], dtype="uint8")
    mask = Tensor.from_numpy(flags)
    result = x.mask_select(mask)
    assert result.is_contiguous() and not result.same_storage(x)
    assert result.dtype == dtype
    np.testing.assert_array_equal(
        result.astype("int64").numpy(), array[np.broadcast_to(flags != 0, array.shape)]
    )
    np.testing.assert_array_equal(x.argwhere().numpy(), np.argwhere(array))
    axes = x.nonzero()
    assert isinstance(axes, tuple)
    for axis, expected in zip(axes, np.nonzero(array), strict=True):
        assert axis.dtype == "int64"
        np.testing.assert_array_equal(axis.numpy(), expected)


def test_scalar_and_empty_coordinates():
    for value in [0, 3]:
        x = Tensor(value, dtype="int64")
        assert x.argwhere().shape == (int(value != 0), 0)
        assert x.nonzero() == ()
    empty = Tensor.zeros((3, 0))
    assert empty.argwhere().shape == (0, 2)
    assert empty.mask_select(Tensor(2, dtype="uint8")).shape == (0,)
    np.testing.assert_array_equal(
        Tensor([1]).mask_select(Tensor([1, 2], dtype="uint8")).numpy(), [1, 1]
    )
    with pytest.raises(ValueError, match="broadcast"):
        Tensor.zeros((2, 3)).mask_select(Tensor.zeros((2, 2), dtype="uint8"))


@pytest.mark.parametrize("dtype", INT_DTYPES + FLOAT_DTYPES)
def test_one_hot_axes_fills_and_ignore_index(dtype):
    labels = np.array([[1, 2, 1], [0, -1, 1]], dtype=np.int64)
    x = Tensor.from_numpy(labels).transpose(0, 1)
    expected = labels.T[..., None] == np.arange(3)
    for dim in [-1, 0, 1, -3]:
        hot = x.one_hot(3, dim=dim, dtype=dtype, ignore_index=-1)
        assert hot.dtype == dtype
        np.testing.assert_array_equal(
            hot.astype("float64").numpy(), np.moveaxis(expected, -1, dim)
        )
        filled = x.one_hot_fill(3, 5, 2, dim=dim, dtype=dtype, ignore_index=-1)
        np.testing.assert_array_equal(
            filled.astype("float64").numpy(),
            np.moveaxis(np.where(expected, 5, 2), -1, dim),
        )


def test_one_hot_precision_and_bounds():
    x = Tensor([1, 0], dtype="int64")
    assert x.one_hot(2).dtype == "float32"
    assert x.one_hot_fill(2, 2**63 - 1, -1, dtype="int64").numpy().tolist() == [
        [-1, 2**63 - 1],
        [2**63 - 1, -1],
    ]
    assert x[:0].one_hot(3).shape == (0, 3)
    with pytest.raises(ValueError):
        x.one_hot(0)
    with pytest.raises(ValueError):
        x.one_hot(1)
    with pytest.raises(ValueError):
        x.one_hot(3, dim=-3)
    with pytest.raises(OverflowError):
        x.one_hot_fill(2, 256, 0, dtype="uint8")


def test_close_broadcast_tolerances_and_special_values():
    values = np.array([[np.nan, np.inf, -np.inf, 0], [1.0, 2.0, 3.0, 4.0]])
    ref = np.array([np.nan, np.inf, np.inf, 1e-9])
    x, y = Tensor.from_numpy(values), Tensor.from_numpy(ref)
    for flag in [True, False]:
        np.testing.assert_array_equal(
            x.is_close(y, equal_nan=flag).numpy(),
            np.isclose(values, ref, equal_nan=flag),
        )
        assert x.all_close(x, equal_nan=flag) is flag
    assert x[:0].all_close(y)
    big = Tensor([2**63 - 1], dtype="int64")
    prev = Tensor([2**63 - 2], dtype="int64")
    assert not big.all_close(prev, rtol=0, atol=0)
    assert big.all_close(prev, rtol=0, atol=1)
    for invalid in [np.nan, np.inf, -1]:
        with pytest.raises(ValueError, match="nonnegative"):
            x.is_close(y, rtol=invalid)
        with pytest.raises(ValueError, match="nonnegative"):
            x.all_close(y, atol=invalid)
