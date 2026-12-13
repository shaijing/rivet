"""Hardware tests for explicit CUDA transfer and cuFFT boundaries."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import rivet

if not hasattr(rivet, "CudaDevice"):
    pytest.skip("build Rivet with --features nvidia-cuda", allow_module_level=True)

from rivet import (
    ComplexTensor,
    CudaComplexTensor,
    CudaDevice,
    CudaEvent,
    CudaStats,
    CudaTensor,
    Tensor,
)
from rivet.autograd import complex_jvp, complex_vjp, grad, no_grad


def test_event_survives_producer_drop_and_cross_thread_wait():
    producer = CudaDevice()
    consumer = producer.fork()
    source = producer.fork()
    data = source.zeros((4096,))
    event = source.record_event()
    del data, source, producer

    def wait_and_record(consumer):
        consumer.wait(event)
        assert consumer.stats().synchronizations == 0
        completed = consumer.record_event()
        consumer.synchronize()
        assert event.is_complete()
        assert consumer.stats().synchronizations == 1
        return completed

    with ThreadPoolExecutor(max_workers=1) as executor:
        completed = executor.submit(wait_and_record, consumer).result()
    del consumer
    completed.synchronize()
    assert completed.is_complete()


def test_stream_copy_lifetime_and_zero_batch():
    d = CudaDevice()
    assert d.ordinal == 0 and d.name and CudaDevice.count() >= 1
    assert isinstance(d.has_async_alloc, bool)
    stream = d.fork()
    assert d.same_context(stream)
    x = np.arange(12, dtype=np.float64).reshape(4, 3)
    t = d.upload(Tensor.from_numpy(x).t())
    assert isinstance(t, CudaTensor)
    assert t.size == 12 and t.storage_bytes == x.nbytes
    assert t.shape == (3, 4) and t.dtype == "float64"
    started = d.record_event()
    assert isinstance(started, CudaEvent)
    stream.wait(started)
    copied = t.copy_to(stream)
    complete = stream.record_event()
    del t
    d.wait(complete)
    d.synchronize()
    assert complete.is_complete()
    complete.synchronize()
    s = d.stats()
    assert isinstance(s, CudaStats)
    assert (
        s.allocations == 2 and s.live_bytes == x.nbytes and s.peak_bytes == 2 * x.nbytes
    )
    assert s.download_bytes == 0 and s.copy_bytes == s.upload_bytes == x.nbytes
    np.testing.assert_array_equal(copied.to_cpu().numpy(), x.T)
    del copied
    assert d.stats().download_bytes == x.nbytes and d.stats().live_bytes == 0
    assert d.zeros((0, 3)).to_cpu().shape == (0, 3)
    with pytest.raises(RuntimeError, match="ordinal"):
        CudaDevice(CudaDevice.count())
    with pytest.raises(RuntimeError):
        CudaComplexTensor.from_packed(d.zeros((3, 2), dtype="int64"))
    with pytest.raises(RuntimeError):
        CudaComplexTensor.from_packed(d.zeros((3, 4)))


def test_async_fanout_drop_aliases_and_grad():
    d = CudaDevice()
    x = Tensor([1.0, 2.0, -3.0]).require_grad()
    t = d.upload(x)
    assert t.requires_grad and not t.detach().requires_grad
    with ThreadPoolExecutor(4) as pool:
        outputs = list(pool.map(lambda _, src=t: src.copy_to(d.fork()), range(8)))
    del t
    loss = sum((y.to_cpu().square().sum() for y in outputs), Tensor(0.0))
    loss.backward()
    np.testing.assert_array_equal(x.grad.numpy(), [16, 32, -48])
    with no_grad():
        assert not d.upload(x).requires_grad
    f = lambda z: d.upload(z).copy_to(d.fork()).to_cpu().square().sum()
    second = grad(lambda z: grad(f)(z).sum())
    np.testing.assert_array_equal(second(x).numpy(), [2, 2, 2])


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
@pytest.mark.parametrize("norm", ["ortho", "backward", "forward"])
@pytest.mark.parametrize("dim", [0, 1, -1])
def test_device_fft_strides_scaling_and_adjoint(dtype, norm, dim):
    d = CudaDevice()
    rng = np.random.default_rng(19)
    shape = (2, 3, 5)

    def sample():
        return (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)

    x, v, w = sample(), sample(), sample()
    tol = 2e-5 if dtype == "complex64" else 2e-12
    z = d.upload_complex(ComplexTensor.from_numpy(x))
    assert z.dtype == dtype and z.shape == shape
    assert z.device.same_context(d) and z.packed.shape == (*shape, 2)
    for n in [None, 1, 6]:
        before = d.stats()
        y = z.fft(dim, n, norm)
        after = d.stats()
        assert after.kernels > before.kernels
        assert after.upload_bytes == before.upload_bytes
        assert after.download_bytes == before.download_bytes
        actual = y.to_cpu().numpy()
        expected = np.fft.fft(x, n=n, axis=dim, norm=norm)
        np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)
        inverse = y.ifft(dim, n, norm)
        np.testing.assert_allclose(
            inverse.to_cpu().numpy(),
            np.fft.ifft(expected, n=n, axis=dim, norm=norm),
            rtol=tol,
            atol=tol,
        )
    dv, dw = [d.upload_complex(ComplexTensor.from_numpy(t)) for t in (v, w)]
    for inverse in (False, True):
        direct = (dv.ifft if inverse else dv.fft)(dim, None, norm)
        transposed = dw.fft_adjoint(dim, norm, inverse=inverse)
        lhs = np.vdot(direct.to_cpu().numpy(), w).real
        rhs = np.vdot(v, transposed.to_cpu().numpy()).real
        np.testing.assert_allclose(lhs, rhs, rtol=tol, atol=tol)
    np.testing.assert_array_equal(z.to_cpu().numpy(), x)


def test_host_complex_ad_matches_device_adjoint():
    d = CudaDevice()
    x = ComplexTensor([1 + 2j, 3 - 1j, -1 + 0j])
    v = x.conj()

    def f(t):
        return d.upload_complex(t).fft(norm="ortho").to_cpu()

    y, pull = complex_vjp(f, x)
    _, dy = complex_jvp(f, x, v)
    jt = d.upload_complex(y).fft_adjoint(norm="ortho").to_cpu()
    np.testing.assert_allclose(jt.numpy(), pull(y).numpy(), atol=1e-12)
    np.testing.assert_allclose(
        dy.numpy(), np.fft.fft(v.numpy(), norm="ortho"), atol=1e-12
    )


@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("n", [2, 5])
def test_resize_uses_device_kernels_in_forward_reverse_and_higher_orders(inverse, n):
    from rivet.autograd import complex_grad, complex_linearize

    device = CudaDevice()
    rng = np.random.default_rng(73)
    sample = rng.normal(size=(2, 3, 4)) + 1j * rng.normal(size=(2, 3, 4))
    x = ComplexTensor.from_numpy(sample)
    direction = x.conj()

    def transform(t):
        z = device.upload_complex(t)
        op = z.ifft if inverse else z.fft
        return op(1, n, "backward").to_cpu()

    y, linear = complex_linearize(transform, x)
    before = device.stats()
    dy = linear(direction)
    after = device.stats()
    assert after.kernels > before.kernels
    assert after.upload_bytes - before.upload_bytes == sample.nbytes
    assert after.download_bytes - before.download_bytes == y.numpy().nbytes
    jt = linear.transpose(y)
    end = device.stats()
    assert end.kernels > after.kernels
    assert end.upload_bytes - after.upload_bytes == y.numpy().nbytes
    assert end.download_bytes - after.download_bytes == sample.nbytes
    mask = np.zeros_like(sample)
    mask[:, : min(n, 3), :] = 1
    scale = 1 / n if inverse else n
    np.testing.assert_allclose(jt.numpy(), scale * sample * mask, atol=1e-12)

    energy_grad = complex_grad(lambda z: transform(z).abs_square().sum())
    hv = complex_jvp(energy_grad, x, direction)[1]
    np.testing.assert_allclose(hv.numpy(), 2 * scale * sample.conj() * mask, atol=1e-12)
    np.testing.assert_allclose(hv.numpy(), 2 * linear.transpose(dy).numpy(), atol=1e-12)


def test_driver_pool_tracks_fanout_without_implicit_host_copies():
    d = CudaDevice()
    x = np.arange(2**18, dtype=np.float32)
    source = d.upload(Tensor.from_numpy(x))
    with ThreadPoolExecutor(4) as workers:
        copies = list(
            workers.map(lambda _, data=source: data.copy_to(d.fork()), range(4))
        )
    del source
    # A same-size allocation encourages the pool to reuse the original block.
    scratch = d.zeros(x.shape)
    d.synchronize()
    assert d.stats().upload_bytes == x.nbytes and not d.stats().download_bytes
    assert d.stats().live_bytes == x.nbytes * 5
    if d.has_async_alloc:
        used, peak = d.pool_bytes()
        assert peak >= used >= d.stats().live_bytes
    for copy in copies:
        np.testing.assert_array_equal(copy.to_cpu().numpy(), x)
    del scratch, copy, copies
    d.synchronize()
    assert d.stats().live_bytes == 0


def test_uploaded_view_survives_host_and_producer_drop():
    producer = CudaDevice()
    consumer = producer.fork()
    expected = np.arange(512 * 512, dtype=np.int32).reshape(512, 512)
    uploaded = producer.upload(Tensor.from_numpy(expected).t())
    copied = uploaded.copy_to(consumer)
    del uploaded, producer
    assert consumer.stats().synchronizations == 0
    np.testing.assert_array_equal(copied.to_cpu().numpy(), expected.T)
