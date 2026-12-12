"""Quartic objectives keep adjoint seeds and both bilinear operands live."""

from itertools import combinations

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import grad


@pytest.mark.parametrize(
    "shape, transform",
    [
        ((1, 3, 4, 2), lambda t: t.avg_pool2d(2, 1, layout="nhwc")),
        ((1, 3, 4, 2), lambda t: t.max_pool2d(2, 1, layout="nhwc")),
        ((1, 3, 4, 2), lambda t: t.adaptive_avg_pool2d((2, 3), layout="nhwc")),
        ((1, 3, 4, 2), lambda t: t.adaptive_max_pool2d((2, 3), layout="nhwc")),
        (
            (1, 3, 4, 2),
            lambda t: t.interpolate2d((5, 2), mode="bilinear", layout="nhwc"),
        ),
        ((4, 6), lambda t: t.fold2d((3, 4), (2, 2), layout="nhwc")),
        ((24,), lambda t: t.rfft(n=25)),
        ((24,), lambda t: t.stft(4, 1)),
    ],
)
def test_quartic_adjoint_seeds(shape, transform):
    x = Tensor.from_numpy(np.arange(1, 25, dtype="float64").reshape(shape))
    c = transform(x).square().sum().item()
    assert c > 0

    def loss(t):
        return transform(t.square() * x).square().sum()

    third = grad(grad(grad(loss)))
    t = Tensor(1.5, dtype="float64")
    assert third(t).item() == pytest.approx(36 * c, rel=1e-11)
    assert grad(third)(t).item() == pytest.approx(24 * c, rel=1e-11)


@pytest.mark.parametrize(
    "shape, kernel, transform",
    [
        ((3, 4, 1), (1, 1, 2, 2), lambda x, w: x.conv2d(w, layout="hwc")),
        ((3, 4, 1), (1, 1, 2, 2), lambda x, w: x.conv_transpose2d(w, layout="hwc")),
        ((12,), (4,), lambda x, w: x.stft(5, 1, w)),
    ],
)
def test_quadratic_in_each_operand(shape, kernel, transform):
    x = Tensor.from_numpy(np.arange(1, 13, dtype="float64").reshape(shape))
    w = Tensor.from_numpy(np.arange(1, 5, dtype="float64").reshape(kernel))
    c = transform(x, w).square().sum().item()
    assert c > 0

    def loss(a, b):
        return transform(a * x, b * w).square().sum()

    a, b = Tensor(1.5, dtype="float64"), Tensor(0.5, dtype="float64")
    for positions in combinations(range(4), 2):
        derivative = loss
        for i in range(4):
            derivative = grad(derivative, int(i in positions))
            if i == 2:
                expected = 4 * c * (b if 3 in positions else a).item()
                assert derivative(a, b).item() == pytest.approx(expected, rel=1e-11)
        assert derivative(a, b).item() == pytest.approx(4 * c, rel=1e-11)


def test_nested_max_pool_uses_the_primal_winner():
    x = Tensor([[[1.0, 2.0], [3.0, 4.0]]], dtype="float64")
    h = 5.0 - x

    def loss(t):
        return (x + t.square() * h).max_pool2d(2).square().sum()

    # The primal picks (4+t²)² near t=1/2, while h would pick the opposite corner.
    fourth = grad(grad(grad(grad(loss))))
    assert fourth(Tensor(0.5, dtype=x.dtype)).item() == 24.0
