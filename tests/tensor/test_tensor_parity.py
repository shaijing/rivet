import numpy as np
import pytest

from rivet import Tensor


def test_tensor_parity_views_roll_and_padding():
    x = Tensor([[3, 1, 1], [4, 2, 0]], dtype="int32")
    column = x.get_on_dim(1, 1)
    windows = x.unfold(1, 2, 1)
    assert x.same_storage(column) and x.same_storage(windows)
    np.testing.assert_array_equal(column.numpy(), [1, 2])
    np.testing.assert_array_equal(windows.numpy(), [[[3, 1], [1, 1]], [[4, 2], [2, 0]]])
    assert windows.strides == (3, 1, 1)
    assert x.unfold(1, 0, 2).shape == (2, 2, 0)
    np.testing.assert_array_equal(x.roll(-1, 1).numpy(), [[1, 1, 3], [2, 0, 4]])
    assert x.roll(3, 1).same_storage(x)
    padded = Tensor.stack_padded([column, x[0]], (3,), fill=-1)
    np.testing.assert_array_equal(padded.numpy(), [[1, 2, -1], [3, 1, 1]])
    assert padded.is_contiguous() and not padded.same_storage(x)


@pytest.mark.parametrize(
    "dtype",
    ["uint8", "uint32", "int16", "int32", "int64", "float16", "float32", "float64"],
)
def test_stack_padded_and_argsort_preserve_numeric_values(dtype):
    x = Tensor([[3, 1, 1], [4, 2, 0]], dtype=dtype)
    padded = Tensor.stack_padded([x.transpose(0, 1), x.narrow(0, 0, 0)], [3, 3], 7)
    assert padded.dtype == dtype
    np.testing.assert_array_equal(padded.numpy()[0], [[3, 4, 7], [1, 2, 7], [1, 0, 7]])
    np.testing.assert_array_equal(padded.numpy()[1], np.full((3, 3), 7))
    indices = x.argsort_last_dim()
    assert indices.dtype == "int64"
    np.testing.assert_array_equal(indices.numpy(), [[1, 2, 0], [2, 1, 0]])


def test_stack_padded_exact_integer_and_half_fill():
    x = Tensor([1], dtype="int64")
    padded = Tensor.stack_padded([x], [2], 2**63 - 1)
    assert int(padded.numpy()[0, 1]) == 2**63 - 1
    y = Tensor.ones((1,), dtype="bfloat16")
    padded = Tensor.stack_padded([y], [2], 1.5)
    np.testing.assert_array_equal(padded.astype("float32").numpy(), [[1.0, 1.5]])


def test_argsort_strided_rows_keep_equal_indices_in_order_and_nans_last():
    x = (
        Tensor(
            [[99, 99], [np.nan, 0.0], [3, -0.0], [1, np.nan], [1, np.nan]],
            dtype="float32",
        )
        .narrow(0, 1, 4)
        .transpose(0, 1)
    )
    np.testing.assert_array_equal(
        x.argsort_last_dim().numpy(), [[2, 3, 1, 0], [0, 1, 2, 3]]
    )
    np.testing.assert_array_equal(
        x.argsort_last_dim(descending=True).numpy(), [[1, 2, 3, 0], [0, 1, 2, 3]]
    )
    assert Tensor.zeros((3, 0)).argsort_last_dim().shape == (3, 0)


def test_log_sum_exp_reduces_distinct_axes_and_handles_nonfinite_values():
    values = np.arange(24, dtype=np.float64).reshape(2, 3, 4) + 1000
    x = Tensor.from_numpy(values).transpose(0, 2)
    assert x.log_sum_exp([]).same_storage(x)
    np.testing.assert_allclose(
        x.log_sum_exp([2, 0, 2]).numpy(),
        np.logaddexp.reduce(values.transpose(2, 1, 0), axis=(0, 2)),
    )
    y = Tensor([[np.inf, 1], [-np.inf, -np.inf], [np.inf, np.nan]])
    np.testing.assert_array_equal(y.log_sum_exp([1]).numpy(), [np.inf, -np.inf, np.nan])


def test_tensor_method_errors_are_forwarded():
    x = Tensor([1, 2, 3], dtype="int32")
    with pytest.raises(RuntimeError, match="invalid narrow"):
        x.get_on_dim(0, 3)
    with pytest.raises(RuntimeError, match="invalid unfold"):
        x.unfold(0, 1, 0)
    with pytest.raises(RuntimeError, match="empty"):
        Tensor.stack_padded([], [3], 0)
    with pytest.raises(RuntimeError, match="shape mismatch"):
        Tensor.stack_padded([x], [2], 0)
    with pytest.raises(OverflowError):
        Tensor.stack_padded([x], [4], 2**32)
    with pytest.raises(RuntimeError, match="invalid dimension"):
        x.roll(1, 1)
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        x.log_sum_exp([0])
    with pytest.raises(RuntimeError, match="invalid dimension"):
        x[0].argsort_last_dim()
