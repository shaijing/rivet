import numpy as np
import pytest

from rivet import Tensor


@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("axes", [None, 0, -1, (0, -1), (2, 0), (1, 0, 2)])
def test_reductions_match_numpy_on_strided_input(axes, keepdim):
    values = np.arange(36, dtype=np.float64).reshape(3, 2, 6) / 10
    view = Tensor.from_numpy(values).transpose(0, 1)[:, :, 1::2]
    expected = values.swapaxes(0, 1)[:, :, 1::2]
    for op in ("sum", "min", "max", "mean", "prod"):
        result = getattr(view, op)(axes, keepdim=keepdim)
        reference = getattr(np, op)(expected, axis=axes, keepdims=keepdim)
        np.testing.assert_allclose(result.numpy(), reference)
    for op in ("std", "var"):
        for correction in (0, 1):
            result = getattr(view, op)(axes, keepdim=keepdim, correction=correction)
            value, mean = getattr(view, op + "_mean")(
                axes, keepdim=keepdim, correction=correction
            )
            reference = getattr(np, op)(
                expected, axis=axes, ddof=correction, keepdims=keepdim
            )
            np.testing.assert_allclose(result.numpy(), reference)
            np.testing.assert_allclose(value.numpy(), reference)
            np.testing.assert_allclose(
                mean.numpy(), expected.mean(axis=axes, keepdims=keepdim)
            )
    np.testing.assert_allclose(
        view.log_sum_exp(dims=axes, keepdim=keepdim).numpy(),
        np.logaddexp.reduce(expected, axis=axes, keepdims=keepdim),
    )


def test_empty_axes_and_invalid_reductions():
    x = Tensor.ones((2, 1, 3))
    for op in ("sum", "mean", "prod", "min", "max", "log_sum_exp"):
        assert getattr(x, op)([]).same_storage(x)
        assert getattr(x, op)().shape == ()
    assert x.log_sum_exp([0, -1, 2], keepdim=True).shape == (1, 1, 1)
    with pytest.raises(ValueError):
        x.sum([2, -1])
    with pytest.raises(ValueError):
        x.std(-4)
    with pytest.raises(RuntimeError, match="requires"):
        x.var(1)
    with pytest.raises(RuntimeError, match="requires"):
        x.std(0, correction=2)
    np.testing.assert_array_equal(x.var(1, correction=0).numpy(), np.zeros((2, 3)))
    empty = x[:, :0]
    np.testing.assert_array_equal(empty.prod((0, 1)).numpy(), np.ones(3))
    assert empty.cummin(1)[0].size == 0
    with pytest.raises(RuntimeError, match="empty"):
        empty.mean((1, 2))
    scalar = Tensor(np.array(4.0))
    assert scalar.prod().shape == ()
    assert scalar.cumsum(0).same_storage(scalar)
    assert scalar.cumsum(-1).same_storage(scalar)
    with pytest.raises(ValueError):
        scalar.cumsum(1)
    assert scalar.var(correction=0).numpy() == 0


def test_scan_indices_ties_nan_and_wraparound():
    data = np.array(
        [[2.0, 1.0, 1.0, 5.0, np.nan, -1.0], [3.0, 4.0, 2.0, 2.0, 2.0, 2.0]]
    )
    x = Tensor.from_numpy(data).transpose(0, 1)
    for op, reference, index in [
        ("cummin", np.minimum, [[0, 1, 1, 1, 4, 4], [0, 0, 2, 2, 2, 2]]),
        ("cummax", np.maximum, [[0, 0, 0, 3, 4, 4], [0, 1, 1, 1, 1, 1]]),
    ]:
        values, indices = getattr(x, op)(-2)
        np.testing.assert_array_equal(
            values.numpy(), reference.accumulate(data.T, axis=0)
        )
        assert indices.dtype == "int64"
        np.testing.assert_array_equal(indices.numpy(), np.asarray(index).T)
    repeated = Tensor([200, 2, 3], dtype="uint8").broadcast_to((4, 3))
    np.testing.assert_array_equal(
        repeated.cumprod(-1).numpy(),
        np.cumprod(repeated.numpy(), axis=1, dtype=np.uint8),
    )
    np.testing.assert_array_equal(
        repeated.cumsum(-1).numpy(), np.cumsum(repeated.numpy(), axis=1, dtype=np.uint8)
    )
    assert repeated.prod().dtype == "uint8"


def test_joint_statistics_special_values_and_integer_accuracy():
    x = Tensor([[0, 1], [1, 2]], dtype="int32")
    assert x.mean([0, 1]).numpy() == 1
    n = 2**63 - 3
    y = Tensor([n, n + 1, n + 2], dtype="int64")
    std, mean = y.std_mean()
    assert std.numpy() == 1 and mean.numpy() == n + 1
    values = Tensor([[np.inf, 0.0], [-np.inf, -np.inf], [np.nan, 1.0]])
    var, mean = values.var_mean(-1)
    np.testing.assert_array_equal(var.numpy(), [np.nan] * 3)
    np.testing.assert_array_equal(mean.numpy(), [np.inf, -np.inf, np.nan])
    stable = Tensor([1e15 - 1, 1e15, 1e15 + 1])
    assert stable.std().numpy() == 1.0
