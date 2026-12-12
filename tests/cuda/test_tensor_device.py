"""The ordinary Tensor API keeps eager computation on CUDA."""

import numpy as np
import pytest

import rivet

if not hasattr(rivet, "CudaDevice"):
    pytest.skip("build Rivet with --features nvidia-cuda", allow_module_level=True)

from rivet import Tensor


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_device_construction_transfer_and_views(dtype):
    a = np.arange(12, dtype=dtype).reshape(3, 4)
    x = Tensor(a, device="cuda")
    assert x.device == "cuda:0" and "cuda:0" in repr(x)
    assert x.supports("matmul") and not x.supports("sin")
    assert x.cuda().same_storage(x)
    assert x.to_device("cuda:0").same_storage(x)
    assert not x.copy_to("cuda").same_storage(x)
    assert x.t().same_storage(x)
    np.testing.assert_array_equal(x.t()[1:3].cpu().numpy(), a.T[1:3])
    np.testing.assert_array_equal(Tensor(a).t().cuda().cpu().numpy(), a.T)
    np.testing.assert_array_equal((x @ x.t()).cpu().numpy(), a @ a.T)
    np.testing.assert_array_equal(x.t().sum(1).cpu().numpy(), a.T.sum(1))
    np.testing.assert_array_equal(x.mean().cpu().item(), a.mean())
    np.testing.assert_array_equal((x * 2 + 3).cpu().numpy(), a * 2 + 3)
    assert Tensor.zeros((2, 0), device="cuda").cpu().shape == (2, 0)


def test_backward_through_copy_and_broadcast():
    x = Tensor([[1.0, 2.0], [3.0, 4.0]], dtype="float32").require_grad()
    b = Tensor.ones((2,), device="cuda:0").require_grad()
    loss = (x.cuda() + b).square().sum()
    assert loss.device == "cuda:0"
    loss.cpu().backward()
    assert x.grad.device == "cpu" and b.grad.device == "cuda:0"
    np.testing.assert_array_equal(x.grad.numpy(), [[4, 6], [8, 10]])
    np.testing.assert_array_equal(b.grad.cpu().numpy(), [12, 16])


def test_explicit_host_boundary():
    x = Tensor.ones((2,), device="cuda")
    for f in [x.numpy, x.__dlpack__, x.sin, lambda: x + x.cpu()]:
        with pytest.raises((ValueError, RuntimeError, BufferError)):
            f()
    with pytest.raises((ValueError, RuntimeError)):
        Tensor.zeros((2,), dtype="int64", device="cuda")
    with pytest.raises(ValueError):
        x.to_device("cuda:-1")


def test_device_products_division_and_gradients():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]], device="cuda").require_grad()
    b = Tensor([2.0, 4.0], device="cuda").require_grad()
    ((a @ a.t()) / b).sum().backward()
    np.testing.assert_allclose(a.grad.cpu().numpy(), [[3.25, 5.0], [2.25, 3.5]])
    np.testing.assert_allclose(b.grad.cpu().numpy(), [-4, -2.25])
    assert (b.detach() @ b.detach()).cpu().item() == 20.0


def test_device_batched_product_and_empty_axes():
    a = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    b = np.arange(8, dtype=np.float32).reshape(4, 2)
    x = Tensor(a).cuda()
    y = Tensor(b).cuda()
    np.testing.assert_array_equal((x @ y).cpu().numpy(), a @ b)
    empty = Tensor.zeros((3, 0), device="cuda")
    np.testing.assert_array_equal(empty.sum(1).cpu().numpy(), np.zeros(3))
    with pytest.raises((ValueError, RuntimeError)):
        empty.mean()
    np.testing.assert_array_equal((empty @ empty.t()).cpu().numpy(), np.zeros((3, 3)))


def test_selection_and_overlapping_window_backward():
    x = Tensor([1.0, 2.0, 3.0, 4.0], device="cuda").require_grad()
    x[1:3].square().sum().backward()
    np.testing.assert_array_equal(x.grad.cpu().numpy(), [0, 4, 6, 0])
    x.zero_grad()
    x.unfold(0, 2, 1).sum().backward()
    np.testing.assert_array_equal(x.grad.cpu().numpy(), [1, 2, 2, 1])


def test_device_function_transforms():
    from rivet.autograd import grad, jvp

    x = Tensor([1.0, 2.0, 3.0], device="cuda")
    _, tangent = jvp(lambda a: a.square(), x, x)
    assert tangent.device == x.device
    np.testing.assert_array_equal(tangent.cpu().numpy(), [2, 8, 18])
    first = grad(lambda a: a.square().sum())
    second = grad(lambda a: first(a).sum())(x)
    assert second.device == x.device
    np.testing.assert_array_equal(second.cpu().numpy(), [2, 2, 2])
