"""Hardware tests. A CUDA device and NVRTC are required for this suite."""

import gc

import numpy as np
import pytest

import rivet

if not hasattr(rivet, "CudaDevice"):
    pytest.skip("build Rivet with --features nvidia-cuda", allow_module_level=True)

from rivet import CudaDevice, Tensor
from rivet.autograd import CudaProgram, TensorSpec, grad, jvp, make_ir, vjp


@pytest.fixture(scope="module")
def device():
    return CudaDevice()


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_device_linearization_does_not_transfer_dynamic_residuals(device, dtype):
    d = device
    x = Tensor([[1, 2], [3, 4]], dtype=dtype)
    b = Tensor([1, -1], dtype=dtype)

    def f(t):
        u = t["x"] + t["b"]
        return {"loss": u.square().sum()}

    p = make_ir(f, {"x": x, "b": b})
    pair = p.linearize_cuda(d)
    xs = {"x": d.upload(x), "b": d.upload(b)}
    vs = {
        "x": d.upload(Tensor([[1, 0], [0, 1]], dtype=dtype)),
        "b": d.upload(Tensor([1, 0], dtype=dtype)),
    }
    seed = {"loss": d.upload(Tensor(2, dtype=dtype))}
    stats = []
    for remat in (False, True):
        start = d.stats()
        y, push = pair(xs, remat=remat)
        assert push.rematerializes == remat
        assert push.captured_bytes == (6 if remat else 4) * np.dtype(dtype).itemsize
        dy = push(vs)
        pull = push.transpose()
        (g,) = pull.apply(seed)
        ddy = pull.transpose()(vs)
        end = d.stats()
        assert start.download_bytes == end.download_bytes
        assert start.upload_bytes == end.upload_bytes
        assert start.synchronizations == end.synchronizations
        stats.append(end.kernels - start.kernels)
        assert y["loss"].to_cpu().item() == 30
        assert dy["loss"].to_cpu().item() == ddy["loss"].to_cpu().item() == 22
        np.testing.assert_array_equal(g["x"].to_cpu().numpy(), [[8, 4], [16, 12]])
        np.testing.assert_array_equal(g["b"].to_cpu().numpy(), [24, 16])
    assert stats[1] > stats[0] > 0


def test_host_edges_reenter_derivative_kernels_and_retain_old_point(device):
    d = device
    p = make_ir(lambda x: x.square() * x, Tensor(1.0))
    cubed = p.compile_cuda(d)
    assert isinstance(cubed, CudaProgram) and cubed.kernel_count == 2

    def f(x):
        return cubed(d.upload(x)).to_cpu()

    x = Tensor(3.0)
    y, pb = vjp(f, x)
    assert y.item() == 27 and f(Tensor(2.0)).item() == 8
    assert pb(Tensor(2.0)).item() == 54
    assert jvp(f, x, Tensor(2.0))[1].item() == 54
    assert grad(grad(f))(x).item() == 18
    assert grad(grad(grad(f)))(x).item() == 6
    assert grad(lambda s: pb(s))(Tensor(2.0)).item() == 27


@pytest.mark.parametrize("batch", [0, 1, 5])
def test_shared_coefficients_collisions_and_nonleading_batch_axes(device, batch):
    p = make_ir(
        lambda x, b: (x @ b).index_select(Tensor([1, 0, 1], dtype="int64"), 1).sum(),
        TensorSpec((2, 3)),
        TensorSpec((3, 2)),
    )
    q = p.grad().vmap(batch, (-1, None), 0)
    xs = (
        Tensor.arange(0, 6 * batch, dtype="float64").reshape((2, 3, batch)),
        Tensor.arange(0, 6, dtype="float64").reshape((3, 2)),
    )
    args = [device.upload(x) for x in xs]
    compiled = q.compile_cuda(device)
    before = device.stats()
    out = compiled(*args)
    after = device.stats()
    assert (
        after.upload_bytes == before.upload_bytes
        and after.download_bytes == before.download_bytes
    )
    for got, expected in zip(out, q(*xs), strict=True):
        np.testing.assert_array_equal(got.to_cpu().numpy(), expected.numpy())


def test_grouped_convolution_and_adjoints(device):
    import torch

    rng = np.random.default_rng(61)
    arrays = [rng.normal(size=s) for s in [(2, 4, 4, 5), (4, 2, 2, 3), (4,)]]
    xs = [Tensor.from_numpy(x) for x in arrays]
    p = make_ir(
        lambda x, w, b: x.conv2d(w, b, groups=2, stride=(2, 1), padding=(1, 0)), *xs
    )
    torch_args = [torch.tensor(a, requires_grad=True) for a in arrays]
    ref = torch.nn.functional.conv2d(
        *torch_args, groups=2, stride=(2, 1), padding=(1, 0)
    )
    seed = rng.normal(size=ref.shape)
    gs = torch.autograd.grad(ref, torch_args, torch.tensor(seed))
    pair = p.linearize_cuda(device)
    args = [device.upload(x) for x in xs]
    dy = device.upload(Tensor.from_numpy(seed))
    start = device.stats()
    y, push = pair(*args)
    actual = push.transpose()(dy)
    assert start.download_bytes == device.stats().download_bytes
    assert start.upload_bytes == device.stats().upload_bytes
    for got, expected in zip((y, *actual), (ref, *gs), strict=True):
        np.testing.assert_allclose(
            got.to_cpu().numpy(), expected.detach().numpy(), rtol=1e-12, atol=1e-12
        )


def test_device_shape_guards_and_lifetime(device):
    d = device.fork()
    p = make_ir(lambda x: (x.sin() + x.exp()).sum(), TensorSpec((8,)))
    f = p.compile_cuda(d)
    x = Tensor.ones((8,), dtype="float64")
    with pytest.raises(ValueError, match="stream"):
        f(device.upload(x))
    with pytest.raises(TypeError):
        f(x)
    with pytest.raises(ValueError, match="expected"):
        f(d.upload(Tensor(1.0)))
    gc.collect()
    live = d.stats().live_bytes
    for _ in range(12):
        out = f(d.upload(x))
    event = d.record_event()
    del out
    event.synchronize()
    gc.collect()
    assert d.stats().live_bytes == live


def test_donation_orders_pending_copy_and_keeps_aliases_valid(device):
    from rivet.autograd import CudaDonationBuffer

    d = device
    reader = d.fork()
    x = Tensor.full((65536,), 3.0, dtype="float32")
    program = make_ir(lambda t: t.square(), x)
    squared = program.compile_cuda(d)
    buffer = d.upload(x)
    original = buffer.copy_to(reader)
    offer = CudaDonationBuffer(buffer)
    del buffer
    before = d.stats().allocations
    out, reused = squared.run_donated(offer)
    assert reused and offer.consumed
    assert before == d.stats().allocations
    np.testing.assert_array_equal(out.to_cpu().numpy(), 9.0)
    np.testing.assert_array_equal(original.to_cpu().numpy(), 3.0)
    with pytest.raises(ValueError, match="consumed"):
        squared.run_donated(offer)
    buffer = d.upload(x)
    alias = CudaDonationBuffer(buffer)
    assert not squared.run_donated(alias)[1]
    _, push = program.linearize_cuda(d)(buffer)
    live = CudaDonationBuffer(buffer)
    del buffer
    assert not squared.run_donated(live)[1]
    np.testing.assert_array_equal(push(d.upload(x.ones_like())).to_cpu().numpy(), 6.0)
    transpose = make_ir(lambda t: t.T, TensorSpec((2, 2))).compile_cuda(d)
    assert not transpose.run_donated(
        CudaDonationBuffer(d.zeros((2, 2), dtype="float64"))
    )[1]


def test_frozen_registry_isolates_streams_and_compiles_transpose(device):
    from rivet.autograd import BackendRegistry, CudaDonationBuffer

    registry = BackendRegistry()
    x = Tensor([1, 2, 3], dtype="float64")
    program = make_ir(lambda t: t.square(), x)
    frozen = program.freeze()
    peer = device.fork()
    first = registry.compile("cuda", frozen, device)
    second = registry.compile("cuda", frozen, peer)
    registry.compile("cuda", frozen, device)
    assert registry.cache_size == 2
    with pytest.raises(ValueError, match="target"):
        registry.compile("native", frozen, peer)
    a = device.upload(x)
    b = a.copy_to(peer)
    with pytest.raises(ValueError, match="stream"):
        first(b)
    y = second(b)
    np.testing.assert_array_equal(y.to_cpu().numpy(), [1, 4, 9])
    offer = CudaDonationBuffer(device.upload(x))
    out, reused = first.run_donated(offer)
    assert reused and offer.consumed
    np.testing.assert_array_equal(out.to_cpu().numpy(), [1, 4, 9])
    pair = program.linearize_ir()
    primal = pair.primal.compile_cuda(device)
    reverse = registry.compile("cuda", pair.transposed, device)
    before = device.stats()
    _, residuals = primal(a)
    (dx,) = reverse(residuals, a)
    after = device.stats()
    assert before.download_bytes == after.download_bytes
    assert before.upload_bytes == after.upload_bytes
    np.testing.assert_array_equal(dx.to_cpu().numpy(), [2, 8, 18])


def test_budgeted_linearization_recomputes_on_device(device):
    from rivet.autograd import RematPolicy

    x = Tensor([1.0, 2.0], dtype="float64")
    p = make_ir(lambda t: t.square().exp().sum(), x)
    pair = p.linearize_cuda(device, policy=RematPolicy.MemoryBudget(0))
    assert pair.residual_schema.activation_bytes == 0
    args = device.upload(x)
    seed = device.upload(Tensor(1.0, dtype="float64"))
    before = device.stats()
    _, push = pair(args)
    assert push.rematerializes
    assert push.captured_bytes == 16
    (dx,) = push.transpose()(seed)
    after = device.stats()
    assert before.download_bytes == after.download_bytes
    assert before.upload_bytes == after.upload_bytes
    np.testing.assert_allclose(dx.to_cpu().numpy(), p.grad()(x)[0].numpy())
