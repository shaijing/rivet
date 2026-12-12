"""Real-pair cotangents and overlap-add for CPU Fourier transforms."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import grad, value_and_grad, vjp

NORMS = ("backward", "forward", "ortho")


def strided(a):
    return Tensor.from_numpy(a.T).permute(tuple(reversed(range(a.ndim))))


@pytest.mark.parametrize("op", ["fft", "fft_complex", "ifft", "rfft", "irfft"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_fourier_vjp_against_torch(op, dtype):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(55)
    paired = op in ("fft_complex", "ifft", "irfft")
    a = rng.normal(size=(4, 3, 2) if paired else (4, 3)).astype(dtype)
    x = strided(a)
    assert x.supports_backward(op)
    assert not x.supports_backward(op, "float16")
    tol = 5e-5 if dtype == "float32" else 1e-10
    for dim, n in [(0, 2), (-1, 7), (0, 4), (-1, 1), (0, 5)]:
        for norm in NORMS:
            value, pullback = vjp(
                lambda z, dim=dim, n=n, norm=norm: getattr(z, op)(dim, n, norm), x
            )
            seed = rng.normal(size=value.shape).astype(dtype)
            actual = pullback(strided(seed))
            ta = torch.tensor(a, requires_grad=True)
            tx = torch.view_as_complex(ta) if paired else ta
            transform = getattr(torch.fft, "fft" if op == "fft_complex" else op)
            ty = transform(tx, n=n, dim=dim, norm=norm)
            if ty.is_complex():
                ty = torch.view_as_real(ty)
            ty.backward(torch.from_numpy(seed))
            np.testing.assert_allclose(
                actual.numpy(), ta.grad.numpy(), rtol=tol, atol=tol
            )


@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize("n", [5, 6])
@pytest.mark.parametrize("onesided", [True, False])
def test_stft_joint_signal_and_window_gradient(norm, n, onesided):
    rng = np.random.default_rng(23)
    signal = rng.normal(size=(2, 3, 9))
    win = rng.normal(size=3)
    weight = rng.normal(size=(2, 3, n // 2 + 1 if onesided else n, 5, 2))
    seed = strided(weight)
    x = strided(signal)
    w = Tensor.from_numpy(np.stack((win, win), axis=1))[:, 1]

    def loss(a, b):
        return (a.stft(n, 2, b, onesided=onesided, norm=norm) * seed).sum()

    value, (dx, dw) = value_and_grad(loss, (0, 1))(x, w)

    def reference(a, b):
        padded = np.pad(a, [(0, 0), (0, 0), (n // 2, n // 2)])
        offset = (n - len(b)) // 2
        window = np.pad(b, (offset, n - len(b) - offset))
        frames = np.lib.stride_tricks.sliding_window_view(padded, n, axis=-1)[
            ..., ::2, :
        ]
        transform = np.fft.rfft if onesided else np.fft.fft
        spectrum = transform(frames * window, norm=norm).swapaxes(-2, -1)
        return np.sum(weight * np.stack((spectrum.real, spectrum.imag), axis=-1))

    np.testing.assert_allclose(
        value.item(), reference(signal, win), atol=1e-10, rtol=1e-10
    )
    h = 1e-6
    for t, u in [
        (rng.normal(size=signal.shape), np.zeros_like(win)),
        (np.zeros_like(signal), rng.normal(size=win.shape)),
    ]:
        numerical = (
            reference(signal + h * t, win + h * u)
            - reference(signal - h * t, win - h * u)
        ) / (2 * h)
        np.testing.assert_allclose(
            np.vdot(dx.numpy(), t) + np.vdot(dw.numpy(), u),
            numerical,
            atol=1e-7,
            rtol=1e-7,
        )


def test_irfft_default_length_and_odd_roundtrip():
    x = Tensor([1.0, 2.0, 3.0, -1.0, 3.0], dtype="float64")
    for norm in NORMS:
        df = grad(
            lambda t, norm=norm: t.rfft(norm=norm).irfft(n=5, norm=norm).square().sum()
        )
        np.testing.assert_allclose(df(x).numpy(), 2 * x.numpy(), rtol=1e-10, atol=1e-10)
    coeffs = x.rfft().require_grad()
    coeffs.irfft().sum().backward()
    np.testing.assert_allclose(
        coeffs.grad.numpy(), [[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]], atol=1e-10
    )


def test_stft_uncovered_samples_and_shared_signal_window():
    x = Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], dtype="float64")
    # Two 3-sample frames with a one-sample gap. The DC real part
    # contributes one gradient per covered position.
    dx = grad(lambda t: t.stft(3, 4, center=False)[0, :, 0].sum())(x)
    np.testing.assert_array_equal(dx.numpy(), [1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0])
    dx = grad(lambda t: t.stft(7, 2, t, center=False)[0, 0, 0])(x)
    np.testing.assert_allclose(dx.numpy(), 2 * x.numpy(), atol=1e-10)
