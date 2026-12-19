"""Specialized result shapes and checked mask/count decompositions."""

import numpy as np
import pytest

import rivet as rv


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    if request.param != "cpu" and not rv.XlaClient.cuda_device_count():
        pytest.skip("requires CUDA")
    return request.param


def test_dynamic_cardinality(device):
    def f(x):
        return (
            x.mask_select(x.gt_scalar(0)),
            x.argwhere(),
            *x.nonzero(),
            *x.unique_with_counts(),
            x.repeat_interleave(x, 0),
            x.bincount(2),
            x.lengths_to_mask(),
        )

    run = rv.jit(f)
    for vals in ([1, 3, 0], [0, 0, 0], [2, 1, 2], [0, 1, 3]):
        a = np.array(vals, dtype=np.int64)
        x = rv.Tensor(vals, dtype="int64", device=device)
        expected = (
            a[a > 0],
            np.argwhere(a),
            *np.nonzero(a),
            *np.unique(a, return_counts=True),
            np.repeat(a, a),
            np.bincount(a, minlength=2),
            np.arange(max(vals))[None, :] < a[:, None],
        )
        for results in (f(x), run(x)):
            for z, ref in zip(results, expected, strict=True):
                assert z.device == device
                np.testing.assert_array_equal(z.cpu().numpy(), ref)


def test_compact_buffers(device):
    client = rv.XlaClient.cpu() if device == "cpu" else rv.XlaClient.cuda(0)
    run = client.jit(lambda t: t.mask_select(t.gt_scalar(1)))
    for vals in ([2, 3, 1], [0, 0, 0], [1, 5, 0]):
        x = rv.Tensor(vals, dtype="int32", device=device)
        y = run.run_buffers(x.to_pjrt_buffer())
        np.testing.assert_array_equal(y.to_tensor().numpy(), [v for v in vals if v > 1])


def test_checked_labels(device):
    def f(x):
        return (
            x.one_hot(4, dim=0, dtype="int32", ignore_index=1),
            x.lengths_to_mask(3, padding_side="left"),
            x.bincount(4, max_bins=4),
        )

    x = rv.Tensor([0, 1, 3], dtype="int64", device=device)
    run = rv.jit(f)
    with pytest.raises(RuntimeError, match="one_hot"):
        run(rv.Tensor([0, 4, 0], dtype="int64", device=device))
    for results in (f(x), run(x)):
        for y, ref in zip(
            results,
            (
                [[1, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 1]],
                [[0, 0, 0], [0, 0, 1], [1, 1, 1]],
                [1, 1, 0, 1],
            ),
            strict=True,
        ):
            np.testing.assert_array_equal(y.cpu().numpy(), ref)


def test_histogram_and_unique(device):
    samples = np.array(
        [-2.0, -1.0, -0.0, 0.0, 1.0, 2.0, np.nan, np.nan, np.inf, -np.inf]
    )
    x = rv.Tensor.from_numpy(samples).to_device(device)
    w = rv.Tensor.arange(10).to_device(device)
    fn = rv.jit(lambda a, b: (*a.histogram(4, weights=b), *a.unique_with_counts()))
    values = fn(x, w)
    expected = (
        *np.histogram(samples[:6], bins=4, weights=np.arange(6)),
        *np.unique(samples, return_counts=True),
    )
    for y, ref in zip(values, expected, strict=True):
        np.testing.assert_array_equal(y.cpu().numpy(), ref)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_subnormal_keys_and_coordinates(device, dtype):
    tiny = np.nextafter(dtype(0), dtype(1))
    data = np.array([tiny, 0.0, -tiny, np.nan, -0.0, tiny, np.nan], dtype=dtype)
    x = rv.Tensor.from_numpy(data).to_device(device)
    expected = np.unique(data, return_counts=True)
    for result, ref in zip(x.unique_with_counts(), expected, strict=True):
        np.testing.assert_array_equal(result.cpu().numpy(), ref)
    np.testing.assert_array_equal(x.argwhere().cpu().numpy(), np.argwhere(data))
    np.testing.assert_array_equal(x.to_mask().cpu().numpy(), data != 0)
    np.testing.assert_array_equal(x.sort().cpu().numpy(), np.sort(data))
