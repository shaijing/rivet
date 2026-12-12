import numpy as np
import pytest

from rivet import Tensor


@pytest.mark.parametrize(
    "dtype",
    [
        "uint8",
        "uint32",
        "int16",
        "int32",
        "int64",
        "float16",
        "bfloat16",
        "float32",
        "float64",
    ],
)
def test_sort_and_topk_match_stable_numpy_for_every_axis(dtype):
    array = np.arange(120, dtype=np.int64).reshape(4, 5, 6) % 7
    x = Tensor.from_numpy(array).astype(dtype)[1:, 1:, 1::2].permute([1, 2, 0])
    data = array[1:, 1:, 1::2].transpose(1, 2, 0)
    for dim in [0, 1, -1]:
        n = data.shape[dim]
        for descending in [False, True]:
            ref = np.argsort(-data if descending else data, axis=dim, stable=True)
            ordered = np.take_along_axis(data, ref, axis=dim)
            values, indices = x.sort_with_indices(dim, descending=descending)
            assert values.dtype == dtype and indices.dtype == "int64"
            assert not values.same_storage(x)
            np.testing.assert_array_equal(indices.numpy(), ref)
            np.testing.assert_array_equal(values.astype("int64").numpy(), ordered)
            np.testing.assert_array_equal(x.argsort(dim, descending).numpy(), ref)
            np.testing.assert_array_equal(
                x.sort(dim, descending).astype("int64").numpy(), ordered
            )
            for k in [0, 1, n - 1, n]:
                for sorted_ in [False, True]:
                    picked = np.take(ref, np.arange(k), axis=dim)
                    if not sorted_:
                        picked = np.sort(picked, axis=dim)
                    expected = np.take_along_axis(data, picked, axis=dim)
                    v, i = x.topk_with_indices(
                        k, dim, largest=descending, sorted=sorted_
                    )
                    np.testing.assert_array_equal(i.numpy(), picked)
                    np.testing.assert_array_equal(v.astype("int64").numpy(), expected)
                    np.testing.assert_array_equal(
                        x.argtopk(k, dim, descending, sorted_).numpy(), picked
                    )
                    np.testing.assert_array_equal(
                        x.topk(k, dim, descending, sorted_).astype("int64").numpy(),
                        expected,
                    )
                    np.testing.assert_array_equal(
                        x.gather(i, dim).astype("int64").numpy(), expected
                    )


def test_nan_sorting_and_extrema_follow_existing_contracts():
    data = np.array(
        [
            [np.nan, 2.0, np.nan, 1.0],
            [4.0, 4.0, -0.0, 0.0],
            [-np.inf, np.inf, np.inf, 0.0],
        ]
    )
    x = Tensor.from_numpy(data)
    for descending in [True, False]:
        ref = np.argsort(-data if descending else data, axis=-1, stable=True)
        np.testing.assert_array_equal(x.argsort_last_dim(descending).numpy(), ref)
        np.testing.assert_array_equal(
            x.argtopk(3, largest=descending).numpy(), ref[:, :3]
        )
        np.testing.assert_array_equal(
            x.topk(4, largest=descending).numpy(),
            np.take_along_axis(data, ref, axis=-1),
        )
    for axis in [0, -1]:
        for kind in ["min", "max"]:
            for keep in [False, True]:
                vals, ids = getattr(x, kind + "_with_indices")(axis, keepdim=keep)
                np.testing.assert_array_equal(
                    vals.numpy(), getattr(x, kind)(axis, keepdim=keep).numpy()
                )
                np.testing.assert_array_equal(
                    ids.numpy(), getattr(x, "arg" + kind)(axis, keepdim=keep).numpy()
                )
    v, i = x.median_with_indices()
    assert np.isnan(v[0].item()) and i[0].item() == 0
    assert np.isnan(x.quantile(0.5)[0].item())


def test_quantiles_and_lower_median():
    data = np.array([9, 4, 2, 4, -5, 8, 1], dtype=np.int32)
    x = Tensor.from_numpy(data).unfold(0, 4, 1)
    windows = np.lib.stride_tricks.sliding_window_view(data, 4)
    for dim in [0, 1]:
        for keep in [False, True]:
            median, ids = x.median_with_indices(dim, keepdim=keep)
            ref = np.quantile(windows, 0.5, axis=dim, method="lower", keepdims=keep)
            np.testing.assert_array_equal(median.numpy(), ref)
            np.testing.assert_array_equal(x.median(dim, keepdim=keep).numpy(), ref)
            positions = np.take(
                np.argsort(windows, axis=dim, stable=True), [1] if keep else 1, axis=dim
            )
            np.testing.assert_array_equal(ids.numpy(), positions)
            for q in [0.0, 0.2, 0.5, 0.75, 1.0]:
                expected = np.quantile(windows, q, axis=dim, keepdims=keep)
                result = x.quantile(q, dim, keepdim=keep)
                assert result.dtype == "float64"
                np.testing.assert_allclose(result.numpy(), expected)
                np.testing.assert_allclose(
                    x.percentile(q * 100, dim, keepdim=keep).numpy(), expected
                )


def test_nan_reductions_and_empty_groups():
    x = Tensor([[np.nan, 2.0, 4.0], [np.nan, np.nan, np.nan]], dtype="float32")
    np.testing.assert_array_equal(x.nan_min().numpy(), [2.0, np.nan])
    np.testing.assert_array_equal(x.nan_max().numpy(), [4.0, np.nan])
    np.testing.assert_array_equal(x.nan_mean().numpy(), [3.0, np.nan])
    np.testing.assert_array_equal(x.nan_sum().numpy(), [6.0, 0.0])
    assert x.nan_min(0, keepdim=True).shape == (1, 3)
    empty = x[:, :0]
    np.testing.assert_array_equal(empty.nan_sum().numpy(), [0.0, 0.0])
    assert np.isnan(empty.nan_mean().numpy()).all()
    for op in ["min_with_indices", "max_with_indices", "median", "nan_min", "nan_max"]:
        with pytest.raises(RuntimeError, match="empty"):
            getattr(empty, op)()
    assert empty.sort().shape == (2, 0)
    assert empty.topk(0).shape == (2, 0)
    assert x[:0].median().shape == (0,)


def test_selection_errors_and_zero_strides():
    x = Tensor([7], dtype="int64").broadcast_to((3, 8))
    np.testing.assert_array_equal(x.argtopk(3).numpy(), [[0, 1, 2]] * 3)
    assert x.median_with_indices()[1].numpy().tolist() == [3] * 3
    with pytest.raises(ValueError):
        x.topk(9)
    with pytest.raises(ValueError):
        x.argsort(2)
    with pytest.raises(ValueError):
        x[0, 0].sort()
    with pytest.raises(ValueError):
        x.quantile(float("nan"))
    with pytest.raises(ValueError):
        x.percentile(-1)


def test_small_k_boundary_on_overlapping_and_broadcast_rows():
    a = np.arange(240, dtype=np.float32) % 17
    a[::11] = np.nan
    tensor = Tensor.from_numpy(a).unfold(0, 128, 16)
    rows = np.lib.stride_tricks.sliding_window_view(a, 128)[::16]
    for k in (1, 8, 16, 17):
        ref = np.argsort(-rows, axis=1, stable=True)[:, :k]
        v, i = tensor.topk_with_indices(k)
        np.testing.assert_array_equal(i.numpy(), ref)
        np.testing.assert_array_equal(v.numpy(), np.take_along_axis(rows, ref, axis=1))
    broadcast = Tensor([1.0, 2.0]).unsqueeze(-1).broadcast_to((2, 128))
    np.testing.assert_array_equal(broadcast.nan_mean().numpy(), [1.0, 2.0])
    np.testing.assert_array_equal(broadcast.nan_sum().numpy(), [128.0, 256.0])
