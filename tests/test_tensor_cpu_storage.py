import numpy as np
import pytest

import rivet as rv


def test_cpu_supports_views_and_compute():
    assert rv.Tensor.ones((1,)).device == "cpu"
    source = rv.Tensor.from_numpy(
        np.arange(6, dtype="float32").reshape(2, 3), device="cpu"
    )
    assert source.device == "cpu"
    assert source.device_index is None
    assert source.is_host_accessible
    assert not hasattr(source, "host_buffer")
    view = source.transpose(0, 1)[1:]
    np.testing.assert_array_equal(view.numpy(), [[1, 4], [2, 5]])
    np.testing.assert_array_equal(
        rv.Tensor.cat([view, view], 1).numpy(), [[1, 4, 1, 4], [2, 5, 2, 5]]
    )
    assert rv.Tensor.stack([view, view]).device == "cpu"
    assert rv.Tensor.full((2,), 2, device="cpu").device == "cpu"
    assert rv.Tensor.arange(6, device="cpu").device == "cpu"
    result = view.square()
    assert result.device == "cpu"
    np.testing.assert_array_equal(result.numpy(), [[1, 16], [4, 25]])


def test_removed_host_device_is_rejected():
    assert not hasattr(rv.Tensor, "host")
    for make in (lambda: rv.Tensor([1.], device="host"),
                 lambda: rv.Tensor.op_info("add", device="host")):
        with pytest.raises(ValueError, match="unsupported device"):
            make()


def test_exclusive_cpu_output_is_computable():
    floats = rv.ExclusiveTensor(rv.Tensor.ones((2,), device="cpu"))
    floats.scale(alpha=2.0)
    np.testing.assert_array_equal(floats.into_tensor().square().numpy(), [4, 4])


def test_leading_cpu_join_mixes_contiguous_and_strided_inputs():
    x = rv.Tensor.arange(6, device="cpu").reshape((3, 2))
    parts = [x[1:], x[1:].transpose(0, 1), x[:1].broadcast_to((2, 2))]
    arrays = [t.numpy() for t in parts]
    stacked = rv.Tensor.stack(parts)
    joined = rv.Tensor.cat([x[:0], *parts, x[:0]])
    assert stacked.device == joined.device == "cpu"
    np.testing.assert_array_equal(stacked.numpy(), np.stack(arrays))
    np.testing.assert_array_equal(joined.numpy(), np.concatenate(arrays))


def test_cpu_preserves_views_and_fuses_layout_with_compute():
    source = rv.Tensor.arange(24, dtype="float32", device="cpu").reshape((6, 4))
    compute = rv.jit(lambda x: x.square() + x)
    for view in (source[1:5].t(), source[2:6].t(), source[:1].broadcast_to((4, 4))):
        cpu = view.cpu()
        assert cpu.same_storage(source)
        assert cpu.strides == view.strides
        assert cpu.storage_offset == view.storage_offset
        assert cpu.storage_bytes == source.storage_bytes
        values = view.numpy()
        np.testing.assert_array_equal(compute(cpu).numpy(), values**2 + values)
        np.testing.assert_array_equal(cpu.square().numpy(), values**2)


def test_cpu_imported_views_keep_jit_runtime_checks():
    divide = rv.jit(lambda x, y: x.floor_divide(y))
    base = rv.Tensor.arange(6, dtype="int32", device="cpu").reshape((3, 2))
    x = base[1:].t().cpu()
    np.testing.assert_array_equal(divide(x, x).numpy(), np.ones((2, 2)))
    with pytest.raises(RuntimeError, match="division by zero"):
        divide(x, base[:2].t().cpu())
