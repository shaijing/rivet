"""Run on physical ranks when present, otherwise two real streams on GPU 0."""

import os

import numpy as np
import pytest

from rivet import CudaDevice, Tensor
from rivet.autograd import CudaMesh, TensorSpec, grad, make_ir, vjp


@pytest.fixture(scope="module")
def mesh():
    root = CudaDevice()
    rank = CudaDevice(1) if CudaDevice.count() > 1 else root.fork()
    if os.environ.get("RIVET_REQUIRE_MULTI_GPU") == "1" and root.ordinal == rank.ordinal:
        pytest.fail("multi-GPU validation requires two visible CUDA devices")
    return CudaMesh([root, rank])


def test_shard_compute_join_transpose_and_shared_parameters(mesh):
    root = mesh.devices[0]
    local = make_ir(
        lambda x, w: {"v": x * w, "loss": (x * w).square().sum()},
        TensorSpec((2, 2)),
        TensorSpec((2,)),
    )
    run = mesh.compile(local)
    x = Tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    w = Tensor([2.0, -3.0])

    def f(a, b):
        parts = mesh.shard(root.upload(a))
        ws = mesh.replicate(root.upload(b))
        rows = run(list(zip(parts, ws, strict=True)))
        return mesh.sum([r["loss"] for r in rows]).to_cpu()

    dx, dw = grad(f, argnums=(0, 1))(x, w)
    np.testing.assert_array_equal(dx.numpy(), 2 * x.numpy() * w.numpy() ** 2)
    np.testing.assert_array_equal(
        dw.numpy(), 2 * w.numpy() * (x.numpy() ** 2).sum(axis=0)
    )
    parts = mesh.shard(root.upload(x), -1)
    before = [d.stats().download_bytes for d in mesh.devices]
    joined = mesh.gather(parts, -1)
    assert before == [d.stats().download_bytes for d in mesh.devices]
    np.testing.assert_array_equal(joined.to_cpu().numpy(), x.numpy())


def test_all_gather_and_reduce_scatter_are_adjoints(mesh):
    a, b = mesh.devices
    x = Tensor([1.0, 2.0])
    y = Tensor([3.0, 4.0])
    u = Tensor([2.0, 3.0, 4.0, 5.0])
    v = Tensor([7.0, 6.0, 9.0, 1.0])

    def gather(x, y):
        return tuple(z.to_cpu() for z in mesh.all_gather([a.upload(x), b.upload(y)]))

    outputs, pull = vjp(gather, x, y)
    expected = mesh.reduce_scatter_sum([a.upload(u), b.upload(v)])
    dx, dy = pull((u, v))
    for got, ref in zip((dx, dy), expected, strict=True):
        np.testing.assert_array_equal(got.numpy(), ref.to_cpu().numpy())
    lhs = sum(
        np.vdot(t.numpy(), s.numpy()) for t, s in zip(outputs, (u, v), strict=True)
    )
    rhs = np.vdot(dx.numpy(), x.numpy()) + np.vdot(dy.numpy(), y.numpy())
    assert lhs == rhs
    result = mesh.all_reduce_sum([a.upload(x), b.upload(y)])
    for t in result:
        np.testing.assert_array_equal(t.to_cpu().numpy(), [4.0, 6.0])


def test_empty_shards_invalid_ranks_and_shapes(mesh):
    d = mesh.devices[0]
    with pytest.raises(ValueError, match="distinct"):
        CudaMesh([d, d])
    with pytest.raises(ValueError, match="divisible"):
        mesh.shard(d.zeros((3,)))
    with pytest.raises(ValueError, match="rank"):
        mesh.sum([d.zeros((2,)), d.zeros((2,))])
    shards = mesh.shard(d.zeros((2, 0)), 1)
    assert mesh.gather(shards, 1).shape == (2, 0)
