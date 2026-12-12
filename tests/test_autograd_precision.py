"""Explicit promotion keeps the original low-precision source outside the graph."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import AutogradError, no_grad, value_and_grad


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_promote_half_views_and_preserve_gradient_snapshots(dtype):
    source = Tensor.from_numpy(np.arange(12, dtype=np.float32)).astype(dtype)
    q = source.reshape((3, 4))[:, 1:3].transpose(0, 1)
    assert not q.supports_backward("square")
    with pytest.raises(AutogradError) as caught:
        q.require_grad()
    assert caught.value.kind == "InvalidLeaf"
    p = q.require_grad_f32()
    assert p.dtype == "float32" and p.is_leaf and p.requires_grad
    assert p.supports_backward("square")
    assert p.is_contiguous() and p.shape == q.shape
    assert not p.same_storage(q) and not p.same_storage(q.require_grad_f32())
    assert q.logical_bytes == 12 and p.storage_bytes == 24
    values = q.astype("float32").numpy()
    np.testing.assert_array_equal(p.detach().numpy(), values)
    loss = p.square().sum()
    loss.backward(retain_graph=True)
    first = p.grad
    loss.backward()
    assert p.grad.dtype == "float32" and p.grad.storage_bytes == 24
    np.testing.assert_array_equal(p.grad.numpy(), 4 * values)
    p.zero_grad()
    assert q.grad is p.grad is None
    np.testing.assert_array_equal(first.numpy(), 2 * values)
    empty = q[:, :0].require_grad_f32()
    empty.sum().backward()
    assert empty.grad.shape == (2, 0)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_promote_before_reduction_and_compare_quantized_input_to_float64(dtype):
    scalar = Tensor(1.0, dtype="float32").astype(dtype)
    q = scalar.broadcast_to((4096,))
    assert q.mean().astype("float32").item() == 1
    assert q.sum().astype("float32").item() == {"float16": 2048, "bfloat16": 256}[dtype]
    with no_grad():
        p = q.require_grad_f32()
    assert p.sum().detach().item() == 4096
    x = scalar.require_grad_f32()
    x.broadcast_to((4096,)).sum().backward()
    x.backward()
    assert x.grad.item() == 4097
    raw = np.array([0.101, -0.333, 1.124, -3.81, -0.8], dtype=np.float64)
    rounded = Tensor.from_numpy(raw).astype(dtype)
    values = rounded.astype("float64").numpy()
    assert not np.array_equal(raw, values)
    x = rounded.require_grad_f32()
    loss, dx = value_and_grad(lambda t: t.square().mean())(x)
    assert loss.dtype == dx.dtype == "float32" and x.grad is None
    np.testing.assert_allclose(loss.item(), np.mean(values**2), rtol=2e-6, atol=1e-8)
    np.testing.assert_allclose(
        dx.numpy(), 2 * values / values.size, rtol=2e-6, atol=1e-8
    )


@pytest.mark.parametrize(
    "dtype,power,expected_low,expected_promoted",
    [
        ("float16", 8, np.inf, 65536.0),
        ("float16", -14, 0.0, 2.0**-28),
        ("bfloat16", 64, np.inf, np.inf),
        ("bfloat16", -68, 0.0, 2.0**-136),
        ("bfloat16", -80, 0.0, 0.0),
    ],
)
def test_overflow_and_underflow_boundaries(
    dtype, power, expected_low, expected_promoted
):
    q = Tensor(2.0**power, dtype="float32").astype(dtype)
    assert q.square().astype("float32").item() == expected_low
    x = q.require_grad_f32()
    y = x.square()
    assert y.detach().item() == expected_promoted
    y.backward()
    assert x.grad.item() == 2.0 ** (power + 1)


@pytest.mark.parametrize("dtype", ["int64", "uint8", "float32", "float64"])
def test_promotion_is_only_for_half_inputs(dtype):
    with pytest.raises(AutogradError) as caught:
        Tensor.ones((1,), dtype=dtype).require_grad_f32()
    assert caught.value.kind == "InvalidLeaf"
    assert caught.value.op == "require_grad_f32"
    assert caught.value.dtype == dtype
