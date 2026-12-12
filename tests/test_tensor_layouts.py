import numpy as np
import pytest

from rivet import Tensor


@pytest.mark.parametrize("dtype", ["uint8", "int32", "float16", "float32", "float64"])
def test_cpu_layout_ops_match_numpy(dtype):
    data = np.arange(120, dtype=dtype).reshape(4, 5, 6)
    x = Tensor.from_numpy(data)
    views = [
        (x[1:3, 1:4, 1:5], data[1:3, 1:4, 1:5]),
        (x[:2, :3, ::2].transpose(1, 2), data[:2, :3, ::2].transpose(0, 2, 1)),
        (
            x[0, 0, :4].broadcast_to((2, 3, 4)),
            np.broadcast_to(data[0, 0, :4], (2, 3, 4)),
        ),
        (
            x[:2, 0].unfold(1, 4, 1),
            np.lib.stride_tricks.sliding_window_view(data[:2, 0], 4, axis=1),
        ),
        (x[2:2], data[2:2]),
    ]
    for view, expected in views:
        other = view[:, :1, :]
        np.testing.assert_array_equal(
            (view + other).numpy(), expected + expected[:, :1, :]
        )
        np.testing.assert_array_equal(view.contiguous().numpy(), expected)
        for axis in range(view.ndim):
            items = [view, view.narrow(axis, 0, 0), view]
            result = Tensor.cat(items, axis)
            np.testing.assert_array_equal(
                result.numpy(), np.concatenate([expected] * 2, axis)
            )
            if expected.shape[axis]:
                idx = [expected.shape[axis] - 1, 0, 0]
                selected = view.index_select(Tensor(idx), axis)
                np.testing.assert_array_equal(
                    selected.numpy(), np.take(expected, idx, axis)
                )
        for axis in range(view.ndim + 1):
            result = Tensor.stack([view, view], axis)
            np.testing.assert_array_equal(
                result.numpy(), np.stack([expected] * 2, axis)
            )
            assert result.is_contiguous() and not result.same_storage(view)


def test_parallel_irregular_matrix_batches_match_numpy():
    rng = np.random.default_rng(14)
    a = rng.standard_normal((17, 8, 2, 16, 32), dtype=np.float32)
    b = rng.standard_normal((8, 16, 1, 12, 32), dtype=np.float32)
    lhs = Tensor.from_numpy(a)[1:].transpose(0, 1)
    rhs = Tensor.from_numpy(b).transpose(3, 4)
    expected = a[1:].swapaxes(0, 1) @ b.swapaxes(3, 4)
    np.testing.assert_allclose((lhs @ rhs).numpy(), expected, rtol=1e-5, atol=1e-5)
