"""Run on physical ranks when present, otherwise two real streams on GPU 0."""

import os

import numpy as np
import pytest

import rivet

if not hasattr(rivet, "CudaDevice"):
    pytest.skip("build Rivet with --features nvidia-cuda", allow_module_level=True)

from rivet import CudaDevice, Tensor
from rivet.autograd import CudaMesh, TensorSpec, grad, jvp, make_ir, no_grad, vjp


@pytest.fixture(scope="module")
def mesh():
    root = CudaDevice()
    rank = CudaDevice(1) if CudaDevice.count() > 1 else root.fork()
    if (
        os.environ.get("RIVET_REQUIRE_MULTI_GPU") == "1"
        and root.ordinal == rank.ordinal
    ):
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


@pytest.mark.parametrize("source_rank", [0, 1])
def test_replicate_respects_recording_on_every_rank(mesh, source_rank):
    source = mesh.devices[source_rank]

    def loss(x, record):
        original = source.upload(x)
        if record:
            copies = mesh.replicate(original)
        else:
            with no_grad():
                copies = mesh.replicate(original)
        assert original.requires_grad
        assert [c.requires_grad for c in copies] == [record, record]
        return (x + mesh.sum(copies).to_cpu()).sum()

    x = Tensor([1.0, 2.0])
    for record, expected in [(False, 1.0), (True, 3.0)]:
        np.testing.assert_array_equal(
            grad(lambda t, record=record: loss(t, record))(x).numpy(), expected
        )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_mesh_matches_single_device_with_nonuniform_seeds(mesh, dtype):
    root, other = mesh.devices
    x = Tensor.from_numpy(np.arange(1, 13, dtype=dtype).reshape(3, 4))
    w = Tensor([[1.0], [-2.0], [0.5]], dtype=dtype)
    seed = Tensor.from_numpy(np.arange(-5, 7, dtype=dtype).reshape(3, 4))

    def model(t, weight):
        return (t * weight).square()

    full = make_ir(model, x, w).compile_cuda(root)
    local = mesh.compile(make_ir(model, TensorSpec((3, 2), dtype=dtype), w))

    def single(t, weight):
        return full(root.upload(t), root.upload(weight)).to_cpu()

    def mapped(t, weight):
        # Start away from the root to exercise transfers in both directions.
        parts = mesh.shard(other.upload(t), -1)
        weights = mesh.replicate(other.upload(weight))
        out = local(list(zip(parts, weights, strict=True)))
        return mesh.gather(out, -1).to_cpu()

    expected, reference = vjp(single, x, w)
    actual, pull = vjp(mapped, x, w)
    np.testing.assert_array_equal(actual.numpy(), expected.numpy())
    for cotangent in (seed, x):
        for got, ref in zip(pull(cotangent), reference(cotangent), strict=True):
            np.testing.assert_array_equal(got.numpy(), ref.numpy())
    tangent = (seed, -w)
    np.testing.assert_array_equal(
        jvp(mapped, (x, w), tangent)[1].numpy(),
        jvp(single, (x, w), tangent)[1].numpy(),
    )
