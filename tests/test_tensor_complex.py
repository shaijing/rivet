"""Complex tensor storage, promotion, arithmetic and packed spectral views."""

import numpy as np
import pytest

from rivet import ComplexTensor as C
from rivet import Tensor
from rivet.autograd import AutogradError, grad


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_numpy_interleaving_is_owned_on_import_and_read_only_on_export(dtype):
    x = np.arange(12).reshape(3, 4)
    values = (x + 1j * (x + 1)).astype(dtype).T[::-1]
    expected = values.copy()
    z = C.from_numpy(values)
    values[0, 0] = 77
    assert z.dtype == dtype and z.device == "cpu"
    assert z.shape == (4, 3) and z.size == 12 and z.ndim == 2
    assert z.packed.shape == (4, 3, 2)
    np.testing.assert_array_equal(z.numpy(), expected, strict=True)
    np.testing.assert_array_equal(z.real.numpy(), expected.real, strict=True)
    np.testing.assert_array_equal(z.imag.numpy(), expected.imag, strict=True)
    np.testing.assert_array_equal(
        z.packed.numpy(), np.stack([expected.real, expected.imag], axis=-1)
    )
    view = np.asarray(z)
    assert not view.flags.writeable and np.shares_memory(view, z.packed.numpy())
    with pytest.raises(ValueError):
        view.flags.writeable = True
    copy = np.array(z, copy=True)
    copy[0, 0] = 0
    del z
    np.testing.assert_array_equal(view, expected, strict=True)
    np.testing.assert_array_equal(
        C.from_numpy(np.array(2 - 3j, dtype=dtype)).numpy(),
        np.array(2 - 3j, dtype=dtype),
        strict=True,
    )


def test_construction_broadcast_and_noninterleaved_views():
    real = Tensor([1.0, 2.0, 3.0], dtype="float32")
    imag = Tensor([[4.0], [5.0]], dtype="float64")
    expected = real.numpy() + 1j * imag.numpy()
    for z in (C.from_parts(real, imag), C(real, imag)):
        np.testing.assert_array_equal(z.numpy(), expected, strict=True)
        assert z.astype("complex64").packed.dtype == "float32"
    parts = Tensor([[2.0, 4.0, 6.0], [1.0, 2.0, 3.0]]).t()
    z = C.from_packed(parts)
    np.testing.assert_array_equal(z.numpy(), [2 + 1j, 4 + 2j, 6 + 3j])
    np.testing.assert_array_equal(C([1, 2], [3, 4]).numpy(), [1 + 3j, 2 + 4j])
    assert C(2 + 3j).shape == ()
    assert C([2, 3], dtype="complex64").dtype == "complex64"
    assert C.from_real(real).dtype == "complex64"
    assert C.from_numpy(np.empty((0, 3), dtype="complex64")).sum().numpy().item() == 0
    with pytest.raises(ValueError):
        C.from_packed(real)
    with pytest.raises(ValueError):
        C.from_packed(Tensor([1, 2], dtype="int64"))
    with pytest.raises(TypeError):
        C.from_numpy(np.array([1.0]))
    with pytest.raises(ValueError):
        _ = C(2 + 3j).H


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_complex_operations_real_promotion_and_batched_hermitian_products(dtype):
    rng = np.random.default_rng(589)
    data = (rng.normal(size=(2, 3, 4)) + 1j * rng.normal(size=(2, 3, 4))).astype(dtype)
    other = np.array([2 - 3j, -1 + 2j, 1 - 2j, 3 - 1j], dtype=dtype)
    z = C.from_numpy(data)
    u = C.from_numpy(other)
    t = Tensor([1.0, 2.0, 3.0, 4.0], dtype="float64")
    real = t.numpy()
    assert (z + t).dtype == (t + z).dtype == "complex128"
    assert (z * 2.5j).dtype == dtype
    tol = 2e-6 if dtype == "complex64" else 2e-14
    for value, expected in [
        (z + u, data + other),
        (z - u, data - other),
        (z * u, data * other),
        (z / u, data / other),
        (t - z, real - data),
        (t * z, real * data),
        (t / z, real / data),
        (z / t, data / real),
        (3j - z, 3j - data),
        (1 / (2 * z), 1 / (2 * data)),
        (z.exp(), np.exp(data)),
        (-z, -data),
        (z.conj(), data.conj()),
        (z.H, data.conj().swapaxes(-1, -2)),
        (z.T, data.swapaxes(-1, -2)),
        (z.H @ z, data.conj().swapaxes(-1, -2) @ data),
        (z @ t, data @ real),
        (t @ u, real @ other),
        (z.matmul(u), data @ other),
        (z.sum(-1), data.sum(-1)),
        (z.sum((0, -1), True), data.sum((0, -1), keepdims=True)),
        (z.sum(), data.sum()),
        (z.abs_square(), np.abs(data) ** 2),
        (abs(z), np.abs(data)),
    ]:
        np.testing.assert_allclose(value.numpy(), expected, rtol=tol, atol=tol)


@pytest.mark.parametrize("norm", ["forward", "backward", "ortho"])
def test_fft_axes_omit_pair_dimension(norm):
    data = np.arange(12).reshape(3, 4) + 1j
    z = C.from_numpy(data)
    for axis in (0, -1):
        spectrum = z.fft(axis, 5, norm)
        ref = np.fft.fft(data, n=5, axis=axis, norm=norm)
        np.testing.assert_allclose(spectrum.numpy(), ref, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(
            spectrum.ifft(axis, 5, norm).numpy(),
            np.fft.ifft(ref, n=5, axis=axis, norm=norm),
            rtol=1e-13,
            atol=1e-13,
        )
    with pytest.raises(ValueError):
        z.fft(2)


def test_component_history_explicit_seed_and_gradient_export():
    z = C(2 + 3j).require_grad()
    with pytest.raises(AutogradError):
        z.numpy()
    with pytest.raises(TypeError):
        (z * z).backward()
    (z * z).backward(C(1 - 1j))
    np.testing.assert_array_equal(z.grad.numpy(), -2 - 10j)
    z.zero_grad()
    assert z.grad is None
    z.abs_square().backward()
    np.testing.assert_array_equal(z.grad.numpy(), 4 + 6j)
    real = Tensor(3.0, dtype="float32")
    imag = Tensor(4.0, dtype="float64")

    def loss(a):
        return C.from_parts(a, imag).abs_square()

    assert grad(loss)(real).item() == 6
    assert grad(grad(loss))(real).item() == 2
