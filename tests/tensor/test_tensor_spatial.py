import numpy as np
import pytest

from rivet import Tensor


def test_integer_pool_resize_and_fold():
    image = Tensor.from_numpy(np.arange(16, dtype=np.uint8).reshape(1, 4, 4))
    np.testing.assert_array_equal(image.max_pool2d(2).numpy(), [[[5, 7], [13, 15]]])
    np.testing.assert_array_equal(
        image.adaptive_max_pool2d((1, 2)).numpy(), [[[13, 15]]]
    )
    np.testing.assert_array_equal(
        image.upsample_nearest2d(2).numpy(), [[[0, 2], [8, 10]]]
    )
    np.testing.assert_array_equal(
        image.interpolate2d(2, mode="nearest-exact").numpy(), [[[5, 7], [13, 15]]]
    )
    seq = Tensor.from_numpy(np.arange(5, dtype=np.int64).reshape(1, 5))
    np.testing.assert_array_equal(seq.upsample_nearest1d(2).numpy(), [[0, 2]])
    np.testing.assert_array_equal(
        seq.unfold(1, 3, 1).fold(1, 5, 1).numpy(), [[0, 2, 6, 6, 4]]
    )
    for invalid in [
        lambda: image.avg_pool2d(2),
        lambda: image.max_pool2d(0),
        lambda: image.max_pool2d(2, layout="ncw"),
        lambda: image.interpolate2d(3, align_corners=True),
        lambda: image.interpolate2d(3, mode="bilinear"),
        lambda: seq.unfold(1, 3, 1).fold(1, 6, 1),
    ]:
        with pytest.raises(ValueError):
            invalid()


def test_padded_pool_and_resize_match_torch():
    torch = pytest.importorskip("torch")
    f = torch.nn.functional
    x = torch.arange(2 * 3 * 5 * 7, dtype=torch.float64).view(2, 3, 5, 7)
    im = Tensor.from_numpy(x.numpy()).permute((0, 2, 3, 1))

    def check(actual, expected):
        assert actual.is_contiguous()
        np.testing.assert_allclose(
            actual.numpy(), expected.permute(0, 2, 3, 1).numpy(), atol=1e-12
        )

    for include in [True, False]:
        args = {"stride": 2, "padding": 1, "count_include_pad": include}
        check(
            im.avg_pool2d((3, 2), layout="nhwc", **args),
            f.avg_pool2d(x, (3, 2), **args),
        )
    check(
        im.adaptive_avg_pool2d([6, 2], layout="nhwc"), f.adaptive_avg_pool2d(x, (6, 2))
    )
    for corners, aa in [(True, False), (False, False), (False, True)]:
        args = {"mode": "bilinear", "align_corners": corners, "antialias": aa}
        expected = f.interpolate(x, (2, 10), **args)
        check(im.interpolate2d((2, 10), layout="nhwc", **args), expected)
        if not aa:
            check(
                im.upsample_bilinear2d((2, 10), layout="nhwc", align_corners=corners),
                expected,
            )


@pytest.mark.parametrize("padding", ["zeros", "reflection", "border"])
@pytest.mark.parametrize("corners", [False, True])
def test_grid_sample_matches_torch(padding, corners):
    torch = pytest.importorskip("torch")
    x = torch.arange(24, dtype=torch.float64).view(1, 2, 3, 4)
    grid = torch.tensor(
        [[[[-1.0, 1.0], [0.25, -0.25], [-3.7, 2.2], [0.1, 0.9]]]], dtype=x.dtype
    )
    im = Tensor.from_numpy(x.numpy()[0]).permute((1, 2, 0))
    for mode in ["nearest", "bilinear"]:
        args = {"mode": mode, "padding_mode": padding, "align_corners": corners}
        expected = torch.nn.functional.grid_sample(x, grid, **args)[0].permute(1, 2, 0)
        actual = im.grid_sample_2d(
            Tensor.from_numpy(grid.numpy()[0]), layout="hwc", **args
        )
        np.testing.assert_allclose(actual.numpy(), expected.numpy(), atol=1e-12)


@pytest.mark.parametrize("ndim", [1, 2])
def test_grouped_dilated_convolutions_and_transpose(ndim):
    torch = pytest.importorskip("torch")
    f = torch.nn.functional
    x = torch.arange(2 * 4 * 6 * 5, dtype=torch.float64).view(2, 4, 6, 5)
    weight = torch.arange(6 * 2 * 3 * 2, dtype=x.dtype).view(6, 2, 3, 2)
    bias = torch.arange(6, dtype=x.dtype)
    if ndim == 1:
        x, weight = x[..., 0], weight[..., 0]
        args = {"stride": 2, "padding": 1, "dilation": 2, "groups": 2}
        extra = 1
        expected = f.interpolate(x, 9, mode="linear")
        actual = Tensor.from_numpy(x.numpy()).interpolate1d(9, mode="linear")
        np.testing.assert_allclose(actual.numpy(), expected.numpy())
    else:
        args = {"stride": (2, 1), "padding": (1, 0), "dilation": (2, 1), "groups": 2}
        extra = (1, 0)
        columns = f.unfold(x, (3, 2), stride=(2, 1), padding=(1, 0), dilation=(2, 1))
        fold_args = {k: v for k, v in args.items() if k != "groups"}
        expected = f.fold(columns, (6, 5), (3, 2), **fold_args)
        actual = Tensor.from_numpy(columns.numpy()).fold2d((6, 5), (3, 2), **fold_args)
        np.testing.assert_array_equal(actual.numpy(), expected.numpy())
    op = f"conv{ndim}d"
    w = Tensor.from_numpy(weight.numpy())
    expected = getattr(f, op)(x, weight, bias, **args)
    out = getattr(Tensor.from_numpy(x.numpy()), op)(
        w, Tensor.from_numpy(bias.numpy()), **args
    )
    np.testing.assert_array_equal(out.numpy(), expected.numpy())
    op = f"conv_transpose{ndim}d"
    actual = getattr(out, op)(w, output_padding=extra, **args)
    expected = getattr(f, op)(expected, weight, output_padding=extra, **args)
    np.testing.assert_array_equal(actual.numpy(), expected.numpy())
