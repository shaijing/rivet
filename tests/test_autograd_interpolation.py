"""Linear sampling transposes and patch extraction for noncontiguous seeds."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import grad, no_grad, vjp


def strided(a):
    return Tensor.from_numpy(a.T.copy()).permute(tuple(reversed(range(a.ndim))))


def check_linear(f, x):
    rng = np.random.default_rng(862)
    h = strided(rng.normal(size=x.shape))
    y, pb = vjp(f, x)
    seed = strided(rng.normal(size=y.shape))
    dx = pb(seed)
    with no_grad():
        assert not f(x.require_grad()).requires_grad
    assert not dx.requires_grad
    np.testing.assert_allclose(
        (dx * x).sum().item(), (y * seed).sum().item(), rtol=1e-10, atol=1e-10
    )
    df = grad(lambda t: f(t).square().sum())
    hv = grad(lambda t: (df(t) * h).sum())(x)
    np.testing.assert_allclose(hv.numpy(), df(h).numpy(), rtol=1e-10, atol=1e-10)
    for step in (1e-5, 1e-6):
        plus, minus = x + step * h, x - step * h
        tangent = (f(plus) - f(minus)) / (2 * step)
        np.testing.assert_allclose(
            (tangent * seed).sum().item(), (dx * h).sum().item(), rtol=1e-6, atol=1e-7
        )
        np.testing.assert_allclose(
            hv.numpy(),
            ((df(plus) - df(minus)) / (2 * step)).numpy(),
            rtol=1e-6,
            atol=1e-7,
        )


@pytest.mark.parametrize("size", [(2, 7), (8, 3), (1, 1)])
@pytest.mark.parametrize(
    "opts",
    [
        {"mode": "nearest"},
        {"mode": "nearest-exact"},
        {"mode": "bilinear"},
        {"mode": "bilinear", "align_corners": True},
        {"mode": "bilinear", "antialias": True},
    ],
)
def test_nhwc_double_transpose_and_finite_differences(size, opts):
    x = strided(np.random.default_rng(998).normal(size=(2, 4, 5, 3)))
    check_linear(lambda t: t.interpolate2d(size, layout="nhwc", **opts), x)


@pytest.mark.parametrize(
    "name",
    [
        "upsample_nearest1d",
        "upsample_nearest2d",
        "upsample_bilinear2d",
        "interpolate1d",
    ],
)
def test_signal_and_short_forms(name):
    one = name.endswith("1d")
    x = strided(np.random.default_rng(73).normal(size=(5, 2) if one else (3, 5, 2)))
    opts = {"mode": "linear", "antialias": True} if name == "interpolate1d" else {}
    check_linear(
        lambda t: getattr(t, name)(
            2 if one else (2, 6), layout="wc" if one else "hwc", **opts
        ),
        x,
    )


@pytest.mark.parametrize(
    "mode,align,aa",
    [
        ("nearest", False, False),
        ("nearest-exact", False, False),
        ("bilinear", False, False),
        ("bilinear", True, False),
        ("bilinear", False, True),
    ],
)
def test_resize_against_torch(mode, align, aa):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(712)
    data, h = (rng.normal(size=(2, 3, 4, 5)) for _ in range(2))
    options = {"mode": mode, "antialias": aa}
    if mode == "bilinear":
        options["align_corners"] = align

    def f(t):
        return t.interpolate2d((2, 7), **options).square().sum()

    x, direction = map(strided, (data, h))
    df = grad(f)
    hv = grad(lambda t: (df(t) * direction).sum())(x)
    z = torch.tensor(data, requires_grad=True)
    y = torch.nn.functional.interpolate(z, (2, 7), **options)
    (g,) = torch.autograd.grad(y.square().sum(), z, create_graph=True)
    (second,) = torch.autograd.grad(g, z, torch.tensor(h))
    for actual, target in [(df(x), g), (hv, second)]:
        np.testing.assert_allclose(
            actual.numpy(), target.detach().numpy(), rtol=1e-10, atol=1e-10
        )


@pytest.mark.parametrize(
    "mode,antialias",
    [("bilinear", False), ("bilinear", True), ("nearest-exact", False)],
)
def test_resize_against_jax(mode, antialias):
    jax = pytest.importorskip("jax")
    rng = np.random.default_rng(19)
    data, h = (rng.normal(size=(4, 5, 2)) for _ in range(2))
    x, direction = map(strided, (data, h))

    def energy(t):
        return (
            t.interpolate2d((2, 7), mode=mode, layout="hwc", antialias=antialias)
            .square()
            .sum()
        )

    def reference(t):
        method = "linear" if mode == "bilinear" else "nearest"
        y = jax.image.resize(t, (2, 7, 2), method=method, antialias=antialias)
        return (y**2).sum()

    x64 = jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
    with x64():
        expected = jax.jvp(jax.grad(reference), (data,), (h,))
    df = grad(energy)
    for actual, target in zip(
        (df(x), grad(lambda t: (df(t) * direction).sum())(x)), expected, strict=True
    ):
        np.testing.assert_allclose(actual.numpy(), target, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("width,step", [(3, 1), (2, 3), (0, 1)])
def test_fold_vs_unfold(width, step):
    x = strided(np.random.default_rng(32).normal(size=(2, 6)))
    windows = x.unfold(1, width, step)

    def fold(t):
        return t.fold(-2, 6, step)

    check_linear(fold, windows)
    np.testing.assert_array_equal(vjp(fold, windows)[1](x).numpy(), windows.numpy())


@pytest.mark.parametrize("layout", ["nchw", "nhwc"])
def test_fold2d_padded_dilated_windows(layout):
    x = strided(np.random.default_rng(987).normal(size=(2, 8, 21)))
    check_linear(
        lambda t: t.fold2d(
            (5, 4),
            (2, 2),
            stride=(2, 1),
            padding=(1, 2),
            dilation=(2, 1),
            layout=layout,
        ),
        x,
    )


@pytest.mark.parametrize("framework", ["torch", "jax"])
def test_fold2d_adjoint_against_frameworks(framework):
    rng = np.random.default_rng(41)
    columns = rng.normal(size=(2, 8, 21))
    seed = rng.normal(size=(2, 2, 5, 4))
    x, g = map(strided, (columns, seed))
    opts = {"stride": (2, 1), "padding": (1, 2), "dilation": (2, 1)}

    def f(t):
        return t.fold2d((5, 4), (2, 2), **opts)

    value, pb = vjp(f, x)
    if framework == "torch":
        torch = pytest.importorskip("torch")
        z = torch.tensor(columns, requires_grad=True)
        image = torch.nn.functional.fold(z, (5, 4), (2, 2), **opts)
        (expected,) = torch.autograd.grad(image, z, torch.tensor(seed))
        result = image.detach().numpy()
    else:
        jax = pytest.importorskip("jax")

        def extract(t):
            patches = jax.lax.conv_general_dilated_patches(
                t,
                (2, 2),
                (2, 1),
                ((1, 1), (2, 2)),
                rhs_dilation=(2, 1),
                dimension_numbers=("NCHW", "OIHW", "NCHW"),
            )
            return patches.reshape(columns.shape)

        x64 = (
            jax.enable_x64
            if hasattr(jax, "enable_x64")
            else jax.experimental.enable_x64
        )
        with x64():
            expected = extract(seed)
            (result,) = jax.linear_transpose(extract, seed)(columns)
    np.testing.assert_allclose(value.numpy(), result, rtol=1e-10, atol=1e-10)
    np.testing.assert_array_equal(pb(g).numpy(), expected)
