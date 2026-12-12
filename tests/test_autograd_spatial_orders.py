"""Check each spatial and spectral capability against real nested transforms."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import AutogradError, grad

# Each map is linear or, for max pooling, locally linear at the test point.
CASES = {
    "conv1d": ((1, 5), lambda x: x.conv1d(Tensor.ones((1, 1, 2), dtype=x.dtype))),
    "conv2d": ((1, 4, 5), lambda x: x.conv2d(Tensor.ones((1, 1, 2, 3), dtype=x.dtype))),
    "conv_transpose1d": (
        (1, 5),
        lambda x: x.conv_transpose1d(Tensor.ones((1, 1, 2), dtype=x.dtype)),
    ),
    "conv_transpose2d": (
        (1, 4, 5),
        lambda x: x.conv_transpose2d(Tensor.ones((1, 1, 2, 3), dtype=x.dtype)),
    ),
    "avg_pool2d": ((1, 4, 5), lambda x: x.avg_pool2d(2, 1)),
    "max_pool2d": ((1, 4, 5), lambda x: x.max_pool2d(2, 1)),
    "adaptive_avg_pool2d": ((1, 4, 5), lambda x: x.adaptive_avg_pool2d((3, 2))),
    "adaptive_max_pool2d": ((1, 4, 5), lambda x: x.adaptive_max_pool2d((3, 2))),
    "fft": ((2, 5), lambda x: x.fft()),
    "fft_complex": ((2, 5, 2), lambda x: x.fft_complex()),
    "ifft": ((2, 5, 2), lambda x: x.ifft()),
    "rfft": ((2, 5), lambda x: x.rfft()),
    "irfft": ((2, 3, 2), lambda x: x.irfft(n=5)),
    "stft": ((2, 5), lambda x: x.stft(4, 1)),
}


@pytest.mark.parametrize("op", sorted(CASES))
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_actual_orders(op, dtype):
    shape, transform = CASES[op]
    values = np.linspace(0.1, 1.5, np.prod(shape), dtype=dtype)
    x = Tensor.from_numpy(values.reshape(shape[::-1])).permute(
        tuple(reversed(range(len(shape))))
    )
    assert x.supports_backward(op)
    assert x.supports_backward(op, dtype, order=1)
    assert x.supports_backward(op, order=2)
    assert x.supports_backward(op, order=3)

    def energy(t):
        return transform(t).square().sum()

    df = grad(energy)
    hv = grad(lambda t: (df(t) * x).sum())
    first, second = df(x), hv(x)
    assert first.shape == second.shape == x.shape
    assert first.dtype == second.dtype == x.dtype
    assert not first.requires_grad and not second.requires_grad

    # For f(x) = ||A x||², Euler's identity and H x = df(x) test both orders.
    tol = 2e-5 if dtype == "float32" else 1e-10
    expected = 2 * energy(x).item()
    assert expected > 0
    np.testing.assert_allclose((first * x).sum().item(), expected, rtol=tol, atol=tol)
    np.testing.assert_allclose(second.numpy(), first.numpy(), rtol=tol, atol=tol)
    third = grad(lambda t: hv(t).sum())(x)
    np.testing.assert_array_equal(third.numpy(), np.zeros(x.shape))
    # A cubic objective also requires the operator to propagate live seeds.
    cubic = grad(lambda t: (transform(t) ** 3).sum())
    curvature = grad(lambda t: (cubic(t) * x).sum())
    action = grad(lambda t: (curvature(t) * x).sum())(x)
    np.testing.assert_allclose(action.numpy(), 2 * cubic(x).numpy(), rtol=tol, atol=tol)


@pytest.mark.parametrize("op", sorted(CASES))
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "int32"])
def test_invalid_leaf_cannot_enter_a_transform(op, dtype):
    shape, transform = CASES[op]
    x = Tensor.ones(shape, dtype=dtype)
    for order in (1, 2, 3, 10):
        assert not x.supports_backward(op, order=order)
    with pytest.raises(AutogradError) as exc:
        grad(lambda t: transform(t).sum())(x)
    assert exc.value.kind == "InvalidLeaf"
