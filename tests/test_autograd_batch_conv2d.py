"""Grouped conv2d uses the ordinary staged matrix, view and indexing rules."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import TensorSpec, grad, make_ir, vmap


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("layout", ["nchw", "nhwc"])
def test_convolution_decomposition_matches_eager_and_its_adjoints(dtype, layout):
    rng = np.random.default_rng(391)

    def sample(shape):
        return Tensor.from_numpy(rng.normal(size=shape).astype(dtype))

    shape = (2, 4, 4, 5) if layout == "nchw" else (2, 4, 5, 4)
    args = sample(shape), sample((6, 2, 2, 3)), sample((6,))
    direction = tuple(sample(x.shape) for x in args)
    options = {
        "stride": (2, 1),
        "dilation": [2, 1],
        "padding": 1,
        "groups": 2,
        "layout": layout,
    }

    def f(x, w, b):
        return x.conv2d(w, b, **options)

    def check(actual, expected):
        tol = 4e-6 if dtype == "float32" else 3e-14
        assert actual.dtype == expected.dtype == dtype
        np.testing.assert_allclose(actual.numpy(), expected.numpy(), rtol=tol, atol=tol)

    p = make_ir(f, *args)
    y, linear = p.linearize()(*args)
    check(y, f(*args))
    check(p.optimized()(*args), y)
    x, w, _ = args
    dx, dw, db = direction
    tangent = f(dx, w, db) + x.conv2d(dw, **options)
    check(linear(*direction), tangent)
    check(linear.transpose().transpose()(*direction), tangent)
    seed = sample(y.shape)
    expected = grad(lambda *xs: (f(*xs) * seed).sum(), (0, 1, 2))(*args)
    for pull in (linear.transpose()(seed), p.vjp()(*args, seed)):
        for a, b in zip(pull, expected, strict=True):
            check(a, b)


@pytest.mark.parametrize("size", [0, 1, 4])
@pytest.mark.parametrize("mapped_weight", [False, True])
def test_unbatched_lanes_share_or_map_filters_in_one_trace(size, mapped_weight):
    calls = []
    x = Tensor.from_numpy(np.arange(size * 24, dtype="float64").reshape(2, size, 3, 4))
    wshape = (4, 1, 2, 2, size) if mapped_weight else (4, 1, 2, 2)
    w = Tensor.from_numpy(np.arange(np.prod(wshape), dtype="float64").reshape(wshape))
    bias = Tensor([1.0, -2.0, 3.0, -4.0])

    def lane(image, filter_):
        calls.append(1)
        return image.conv2d(filter_, bias, groups=2)

    mapped = vmap(
        lane,
        in_axes=(1, -1 if mapped_weight else None),
        out_axes=-1,
        strategy="program",
    )
    y = mapped(x, w)
    assert calls == [1] and y.shape == (4, 2, 3, size)
    for i in range(size):
        kernel = w[..., i] if mapped_weight else w
        expected = x[:, i].conv2d(kernel, bias, groups=2)
        np.testing.assert_array_equal(y.numpy()[..., i], expected.numpy())


def test_padding_skips_nonfinite_weights_and_derivatives_preserve_mixed_terms():
    x = Tensor([[[2.0]]])
    w = Tensor([[[[float("nan"), 3.0, float("inf")]]]])
    loss = make_ir(lambda a, b: a.conv2d(b, padding=(0, 1)).sum(), x, w)
    assert loss(x, w).item() == 6
    first = loss.grad()
    dx, dw = first(x, w)
    np.testing.assert_array_equal(dx.numpy(), [[[3]]])
    np.testing.assert_array_equal(dw.numpy(), [[[[0, 2, 0]]]])
    mixed = make_ir(lambda a, b: first(a, b)[0].sum(), x, w).grad()
    np.testing.assert_array_equal(mixed(x, w)[1].numpy(), [[[[0, 1, 0]]]])


def test_geometry_is_validated_on_empty_batches():
    x, w = TensorSpec((0, 4, 4, 5)), TensorSpec((6, 2, 2, 3))

    def trace(**opts):
        return make_ir(lambda a, b: a.conv2d(b, **opts), x, w)

    assert trace(groups=2).output_specs == TensorSpec((0, 6, 3, 3))
    for options in (
        {"groups": 0},
        {"groups": 1},
        {"groups": 2, "dilation": 0},
        {"groups": 2, "stride": [0, 1]},
        {"groups": 2, "layout": "unknown"},
    ):
        with pytest.raises(ValueError):
            trace(**options)
    with pytest.raises(ValueError, match="bias"):
        make_ir(lambda a, b: a.conv2d(b, Tensor([1.0]), groups=2), x, w)


def test_compiled_padded_convolution_and_gradient_match_eager():
    args = (
        Tensor.from_numpy(np.arange(-4, 8, dtype="float64").reshape(1, 2, 2, 3)),
        Tensor.from_numpy(np.arange(-4, 2, dtype="float64").reshape(2, 1, 1, 3)),
        Tensor([-4.0, -3.0]),
    )

    def f(x, w, b):
        return x.conv2d(w, b, padding=(0, 1), groups=2)

    def loss(x, w, b):
        return f(x, w, b).square().sum()

    compiled = make_ir(f, *args).compile()
    np.testing.assert_array_equal(compiled(*args).numpy(), f(*args).numpy())
    compiled_grad = make_ir(loss, *args).grad().compile()
    expected = grad(loss, (0, 1, 2))(*args)
    for actual, reference in zip(compiled_grad(*args), expected, strict=True):
        np.testing.assert_array_equal(actual.numpy(), reference.numpy())
