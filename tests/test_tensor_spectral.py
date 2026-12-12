import numpy as np
import pytest

from rivet import Tensor


def as_complex(t):
    a = t.numpy()
    return a[..., 0] + 1j * a[..., 1]


@pytest.mark.parametrize("norm", ["backward", "forward", "ortho"])
@pytest.mark.parametrize(("dim", "n"), [(0, 3), (-1, 7), (1, 2)])
def test_fft_on_strided_inputs(dim, n, norm):
    x = Tensor.from_numpy(np.arange(60, dtype=np.float64).reshape(4, 3, 5)).transpose(
        0, 2
    )
    a = x.numpy()
    full = x.fft(dim, n, norm)
    half = x.rfft(dim, n, norm)
    expected = np.fft.fft(a, n=n, axis=dim, norm=norm)
    np.testing.assert_allclose(as_complex(full), expected, atol=1e-12)
    np.testing.assert_allclose(
        as_complex(half), np.fft.rfft(a, n=n, axis=dim, norm=norm), atol=1e-12
    )
    padded = np.fft.ifft(expected, axis=dim, norm=norm)
    np.testing.assert_allclose(
        as_complex(full.ifft(dim, norm=norm)), padded, atol=1e-12
    )
    np.testing.assert_allclose(
        half.irfft(dim, n, norm).numpy(), padded.real, atol=1e-12
    )
    np.testing.assert_allclose(
        as_complex(full.fft_complex(dim, norm=norm)),
        np.fft.fft(expected, axis=dim, norm=norm),
        atol=1e-12,
    )


@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize("onesided", [False, True])
def test_stft_centered_short_window(center, onesided):
    a = np.arange(20, dtype=np.float32).reshape(2, 10)
    window = np.array([0.5, 1.0, 0.5], dtype=np.float32)
    y = Tensor.from_numpy(a).stft(
        5, 2, Tensor.from_numpy(window), center=center, onesided=onesided
    )
    if center:
        a = np.pad(a, [(0, 0), (2, 2)])
    frames = np.lib.stride_tricks.sliding_window_view(a, 5, axis=-1)[:, ::2]
    transform = np.fft.rfft if onesided else np.fft.fft
    expected = transform(frames * np.pad(window, 1)).transpose(0, 2, 1)
    np.testing.assert_allclose(as_complex(y), expected, atol=5e-6)


def test_fft_validation_and_empty_lanes():
    x = Tensor.from_numpy(np.empty((2, 0), dtype=np.float32))
    np.testing.assert_array_equal(x.rfft(n=4).numpy(), np.zeros((2, 3, 2)))
    for fn in [x.rfft, x.irfft, lambda: x.fft(norm="other"), lambda: x.stft(2, 0)]:
        with pytest.raises(ValueError):
            fn()
