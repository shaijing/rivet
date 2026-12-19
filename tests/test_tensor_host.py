import numpy as np
import pytest

import rivet as rv


def test_host_is_explicit_and_data_only():
    assert rv.Tensor.ones((1,)).device == "cpu"
    host = rv.Tensor.from_numpy(
        np.arange(6, dtype="float32").reshape(2, 3), device="host"
    )
    assert host.device == "host"
    assert host.device_index is None
    assert host.is_host_accessible
    assert rv.Tensor.op_info("add", device="host")["supported_dtypes"] == []
    assert host.host_buffer().to_tensor((3, 2)).device == "host"
    view = host.transpose(0, 1)[1:]
    np.testing.assert_array_equal(view.numpy(), [[1, 4], [2, 5]])
    np.testing.assert_array_equal(
        rv.Tensor.cat([view, view], 1).numpy(), [[1, 4, 1, 4], [2, 5, 2, 5]]
    )
    assert rv.Tensor.stack([view, view]).device == "host"
    assert rv.Tensor.full((2,), 2, device="host").device == "host"
    assert rv.Tensor.arange(6, device="host").device == "host"
    result = view.cpu().square().host()
    assert result.device == "host"
    np.testing.assert_array_equal(result.numpy(), [[1, 16], [4, 25]])


def test_host_rejects_computation_and_tracing():
    x = rv.Tensor([1.0, 2.0], device="host")
    for call in (
        lambda: x.sin(),
        lambda: x + x,
        lambda: rv.jit(lambda t: t)(x),
        lambda: rv.jvp(lambda t: t, x, x),
        lambda: rv.vjp(lambda t: t, x),
        lambda: rv.jet(lambda t: t, x, [x]),
    ):
        with pytest.raises(RuntimeError, match="does not support"):
            call()


def test_host_exclusive_writes_are_limited_to_data_copy():
    source = rv.Tensor.arange(4, dtype="int32", device="host").reshape((2, 2))
    dest = rv.ExclusiveTensor(source.zeros_like())
    dest.copy_from(source.transpose(0, 1))
    np.testing.assert_array_equal(dest.into_tensor().numpy(), [[0, 2], [1, 3]])
    floats = rv.ExclusiveTensor(rv.Tensor.ones((2,), device="host"))
    with pytest.raises((ValueError, RuntimeError)):
        floats.scale(alpha=2.0)


def test_leading_host_join_mixes_contiguous_and_strided_inputs():
    x = rv.Tensor.arange(6, device="host").reshape((3, 2))
    parts = [x[1:], x[1:].transpose(0, 1), x[:1].broadcast_to((2, 2))]
    arrays = [t.numpy() for t in parts]
    stacked = rv.Tensor.stack(parts)
    joined = rv.Tensor.cat([x[:0], *parts, x[:0]])
    assert stacked.device == joined.device == "host"
    np.testing.assert_array_equal(stacked.numpy(), np.stack(arrays))
    np.testing.assert_array_equal(joined.numpy(), np.concatenate(arrays))


def test_cpu_preserves_host_views_and_fuses_layout_with_compute():
    host = rv.Tensor.arange(24, dtype="float32", device="host").reshape((6, 4))
    compute = rv.jit(lambda x: x.square() + x)
    for view in (host[1:5].t(), host[2:6].t(), host[:1].broadcast_to((4, 4))):
        cpu = view.cpu()
        assert cpu.same_storage(host)
        assert cpu.strides == view.strides
        assert cpu.storage_offset == view.storage_offset
        assert cpu.storage_bytes == host.storage_bytes
        values = view.numpy()
        np.testing.assert_array_equal(compute(cpu).numpy(), values**2 + values)
        np.testing.assert_array_equal(cpu.square().numpy(), values**2)


def test_cpu_imported_views_keep_jit_runtime_checks():
    divide = rv.jit(lambda x, y: x.floor_divide(y))
    base = rv.Tensor.arange(6, dtype="int32", device="host").reshape((3, 2))
    x = base[1:].t().cpu()
    np.testing.assert_array_equal(divide(x, x).numpy(), np.ones((2, 2)))
    with pytest.raises(RuntimeError, match="division by zero"):
        divide(x, base[:2].t().cpu())
