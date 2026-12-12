import numpy as np
import pytest

from rivet import Tensor


def test_signed_axes_for_views_joins_and_reductions():
    data = np.arange(24, dtype=np.int32).reshape(2, 3, 4)
    x = Tensor.from_numpy(data)
    assert x.normalize_axes([-1, 0, -2]) == [2, 0, 1]
    assert x.normalize_axes([]) == []
    assert x.normalize_insert_axis(-1) == 3
    with pytest.raises(ValueError, match="duplicate"):
        x.normalize_axes([-3, 0])
    for axis in [-4, 3]:
        with pytest.raises(ValueError):
            x.normalize_axis(axis)
    assert x[0, 0, 0].normalize_insert_axis(-1) == 0
    np.testing.assert_array_equal(x.transpose(-1, -2).numpy(), data.swapaxes(-1, -2))
    np.testing.assert_array_equal(
        x.permute([-1, 0, 1]).numpy(), data.transpose(2, 0, 1)
    )
    np.testing.assert_array_equal(
        Tensor.cat([x, x], -1).numpy(), np.concatenate([data, data], -1)
    )
    np.testing.assert_array_equal(
        Tensor.stack([x, x], -4).numpy(), np.stack([data, data], -4)
    )
    np.testing.assert_array_equal(x.narrow(-1, 1, 2).numpy(), data[:, :, 1:3])
    np.testing.assert_array_equal(x.get_on_dim(-2, 1).numpy(), data[:, 1])
    np.testing.assert_array_equal(x.roll(-2, -1).numpy(), np.roll(data, -2, -1))
    np.testing.assert_array_equal(
        x.index_select(Tensor([2, 0]), -1).numpy(), data[:, :, [2, 0]]
    )
    np.testing.assert_array_equal(
        x.pad_with_same(-1, 1, 2).numpy(),
        np.pad(data, [(0, 0), (0, 0), (1, 2)], "edge"),
    )
    np.testing.assert_array_equal(x.argmax(-1).numpy(), data.argmax(-1))
    np.testing.assert_array_equal(x.argmin(-2).numpy(), data.argmin(-2))
    assert x.unfold(-1, 2, 1).shape == (2, 3, 3, 2)
    with pytest.raises(ValueError):
        x.sum((1, -2))
    np.testing.assert_array_equal(
        x.astype("float32").log_sum_exp([1, -2]).numpy(),
        x.astype("float32").log_sum_exp(1).numpy(),
    )


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
def test_elementwise_math_on_noncontiguous_rows(dtype):
    x = (
        Tensor(
            [[-3.0, -1.0, -0.0, 0.0, 0.125, 1.0, 2.0, 4.0, np.inf, np.nan]], dtype=dtype
        )
        .broadcast_to((3, 10))
        .t()
    )
    as_type = "float64" if dtype == "float64" else "float32"
    arr = x.astype(as_type).numpy()
    tol = {"float16": 1e-3, "bfloat16": 1e-2, "float32": 2e-6, "float64": 1e-14}[dtype]
    with np.errstate(all="ignore"):
        for name in [
            "exp",
            "log",
            "log1p",
            "expm1",
            "sqrt",
            "square",
            "recip",
            "rsqrt",
            "floor",
            "ceil",
            "trunc",
            "round",
            "sign",
        ]:
            fn = {"recip": np.reciprocal, "rsqrt": lambda x: 1 / np.sqrt(x)}.get(
                name
            ) or getattr(np, name)
            result = getattr(x, name)()
            assert result.dtype == dtype and result.is_contiguous()
            np.testing.assert_allclose(
                result.astype(as_type).numpy(),
                fn(arr),
                rtol=tol,
                atol=0,
                equal_nan=True,
            )
    assert np.signbit(x.sign().astype(as_type).numpy()[2]).all()
    np.testing.assert_array_equal(
        x.clamp_min(0).astype(as_type).numpy(), np.fmax(arr, 0)
    )
    np.testing.assert_array_equal(
        x.clamp_max(1).astype(as_type).numpy(), np.fmin(arr, 1)
    )


def test_elementwise_extrema_and_rounding():
    x = Tensor([[-0.0, 2.5, 1.5], [0.0, np.nan, 3.5]])
    row = Tensor([0.0, 1.0, 4.0])
    for name, fn in [("minimum", np.fmin), ("maximum", np.fmax)]:
        np.testing.assert_array_equal(
            getattr(x, name)(row).numpy(), fn(x.numpy(), row.numpy())
        )
        np.testing.assert_array_equal(getattr(x, name)(2.0).numpy(), fn(x.numpy(), 2.0))
        with pytest.raises((ValueError, RuntimeError)):
            getattr(x, name)(row, broadcast=False)
    assert np.signbit(x.minimum(-0.0).numpy()[1, 0])
    assert not np.signbit(x.maximum(0.0).numpy()[0, 0])
    np.testing.assert_array_equal(round(x).numpy(), np.round(x.numpy()))
    np.testing.assert_array_equal(round(x, 1).numpy(), x.round_to(1).numpy())
    with pytest.raises(ValueError, match="decimal"):
        x.round_to(-(2**31))
    with pytest.raises(OverflowError):
        Tensor([255], dtype="uint8").round_to(-1)
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        Tensor([4]).sqrt()
    assert Tensor([2**53 + 3]).round_to(-1)[0].item() == 9_007_199_254_741_000


def test_numeric_capabilities():
    x = Tensor.ones([1])
    for op in ["exp", "log1p", "sqrt", "rsqrt", "dot", "norm"]:
        assert x.supports(op) and not x.supports(op, "int64")
    for op in [
        "square",
        "sign",
        "round",
        "maximum",
        "is_nan",
        "prod",
        "std_mean",
        "cummax",
    ]:
        assert x.supports(op) and x.supports(op, "int64")
    assert x.supports("one_hot", "int32") and not x.supports("one_hot")
    assert x.supports("any", "uint8") and not x.supports("any", "int32")
