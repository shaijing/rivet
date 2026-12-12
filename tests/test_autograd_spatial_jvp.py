"""Direct directional sweeps of spatial primitives and their pullbacks."""

from itertools import product

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import grad, linearize


def direct(fn, x, direction):
    _, lin = linearize(fn, x)
    value, report = lin.apply_with_stats(direction)
    assert report.direct > 0
    assert not report.local_transposes
    assert report.basis_rows == 0
    return value


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_quadratic_maps_and_gradients(dtype):
    rng = np.random.default_rng(836)

    def data(shape):
        return Tensor.from_numpy(rng.normal(size=shape).astype(dtype))

    x = data((1, 2, 4, 5)).movedim(1, -1)
    w = data((2, 2, 2, 2))
    b = data((2,))
    columns = data((8, 12))
    signal = data((2, 7))
    one = Tensor(1.0, dtype=dtype)
    tol = 1e-4 if dtype == "float32" else 1e-11
    for fn in (
        lambda t: (t * x).conv2d(t * w, t.square() * b, layout="nhwc"),
        lambda t: (t * x).conv_transpose2d(t * w, layout="nhwc"),
        lambda t: (t.square() * x).max_pool2d(2, 1, layout="nhwc"),
        lambda t: (t.square() * x).adaptive_avg_pool2d((2, 3), layout="nhwc"),
        lambda t: (t.square() * x).interpolate2d(
            (7, 9), mode="bilinear", layout="nhwc"
        ),
        lambda t: (t.square() * columns).fold2d((4, 5), (2, 2), layout="nhwc"),
        lambda t: (t.square() * signal).rfft(n=9),
        lambda t: (t * signal).stft(5, 1, t * b),
    ):
        primal = fn(one)
        c = primal.square().sum().item()
        assert c > 0.0
        tangent = direct(fn, one, one)
        np.testing.assert_allclose(
            tangent.numpy(), 2 * primal.numpy(), rtol=tol, atol=tol
        )

        def loss(t, fn=fn):
            return fn(t).square().sum()

        def action(t, loss=loss):
            return direct(grad(loss), t, t)

        # d²(c t⁴)/dt² times the live direction t equals 12 c t³.
        assert action(one).item() == pytest.approx(12 * c, rel=tol)
        assert grad(action)(one).item() == pytest.approx(36 * c, rel=tol)


def test_grid_mixed_jvps():
    image = Tensor([[[1.0], [2.0]], [[3.0], [8.0]]], dtype="float64")
    direction = Tensor.ones((1, 1, 2), dtype="float64")
    one = Tensor(1.0, dtype="float64")
    point = Tensor(0.125, dtype="float64")

    def sample(t):
        return (image * t).grid_sample_2d(direction * t, layout="hwc").sum()

    def push(fn):
        return lambda x: direct(fn, x, one)

    # 3.5t + 7t² + 4t³ inside this cell.
    for modes in product((push, grad), repeat=3):
        fn = sample
        for mode, expected in zip(modes, (5.4375, 17.0, 24.0), strict=True):
            fn = mode(fn)
            assert fn(point).item() == expected


def test_spatial_large_output_and_primal_max_selection():
    image = Tensor([[[1.0, 2.0], [3.0, 4.0]]], dtype="float64")
    direction = 5.0 - image
    assert direct(lambda t: t.max_pool2d(2), image, direction).sum().item() == 1.0
    result = direct(
        lambda t: t.interpolate2d((256, 512), mode="nearest"), image, direction
    )
    np.testing.assert_array_equal(
        result.numpy(), direction.numpy().repeat(128, 1).repeat(256, 2)
    )
