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
        Tensor.zeros((2,), dtype="int64", device="cuda").sin()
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


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_comparison_masks_and_paired_extrema(dtype):
    a = np.array(
        [[np.nan, 1.5], [-0.0, +0.0], [np.inf, -np.inf], [5.0, 1.0]], dtype=dtype
    )
    b = np.array([np.nan, 0.0, np.inf, 2.0], dtype=dtype)
    x = Tensor(a).cuda().t()
    y = Tensor(b).cuda()
    for name, op in [
        ("eq", np.equal),
        ("ne", np.not_equal),
        ("lt", np.less),
        ("le", np.less_equal),
        ("gt", np.greater),
        ("ge", np.greater_equal),
    ]:
        assert x.supports(name)
        mask = getattr(x, name)(y)
        assert mask.dtype == "uint8" and mask.device == x.device
        np.testing.assert_array_equal(mask.cpu().numpy(), op(a.T, b))
        scalar = getattr(x, name)(1.5)
        np.testing.assert_array_equal(scalar.cpu().numpy(), op(a.T, 1.5))
    for name in ("minimum", "maximum"):
        for bound in (y, 0.0):
            cpu_bound = bound.cpu() if isinstance(bound, Tensor) else bound
            expected = getattr(Tensor(a).t(), name)(cpu_bound).numpy()
            result = getattr(x, name)(bound).cpu().numpy()
            np.testing.assert_array_equal(result, expected)
            np.testing.assert_array_equal(
                np.signbit(result[expected == 0]), np.signbit(expected[expected == 0])
            )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_extrema_first_index_across_lanes(dtype):
    data = np.zeros((515, 3), dtype=dtype)
    data[[245, 257], 0] = np.nan
    data[[255, 512], 1] = 7
    data[[254, 513], 2] = -7
    x = Tensor(data).cuda().t()
    for name in ("min", "max", "argmin", "argmax"):
        assert x.supports(name)
        for dim in (0, 1):
            result = getattr(x, name)(dim, keepdim=True)
            assert result.device == x.device
            assert result.dtype == ("int64" if name.startswith("arg") else dtype)
            expected = getattr(np, name)(data.T, axis=dim, keepdims=True)
            np.testing.assert_array_equal(result.cpu().numpy(), expected)
        with pytest.raises((ValueError, RuntimeError)):
            getattr(Tensor.zeros((3, 0), device="cuda", dtype=dtype), name)(1)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_elementwise_dispatch_matches_cpu(dtype):
    a = np.array([[0.125, 0.75, 1.5], [2.5, 3.5, 4.25]], dtype=dtype)
    cpu = Tensor(a).t()
    gpu = Tensor(a).cuda().t()
    for name in (
        "exp",
        "log",
        "log1p",
        "expm1",
        "sqrt",
        "recip",
        "rsqrt",
        "ceil",
        "floor",
        "trunc",
        "sign",
    ):
        assert gpu.supports(name)
        result = getattr(gpu, name)()
        assert result.device == gpu.device and result.dtype == dtype
        np.testing.assert_allclose(
            result.cpu().numpy(),
            getattr(cpu, name)().numpy(),
            rtol=2e-6 if dtype == "float32" else 1e-13,
        )
    for decimals in (-1, 0, 1, 2):
        np.testing.assert_array_equal(
            gpu.round_to(decimals).cpu().numpy(), cpu.round_to(decimals).numpy()
        )
    with pytest.raises((ValueError, RuntimeError)):
        gpu.round_to(400)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_extrema_backpropagate_tied_seeds_on_device(dtype):
    x = Tensor(
        [[1.0, 3.0, 3.0], [np.nan, 1.0, np.nan]], dtype=dtype, device="cuda"
    ).require_grad()
    x.max(1).backward(Tensor([2.0, 6.0], dtype=dtype, device="cuda"))
    assert x.grad.device == x.device
    np.testing.assert_array_equal(
        x.grad.cpu().numpy(), [[0.0, 1.0, 1.0], [3.0, 0.0, 3.0]]
    )
    x.zero_grad()
    y = Tensor([1.0, 2.0, 4.0], dtype=dtype, device="cuda").require_grad()
    x.minimum(y).sum().backward()
    np.testing.assert_array_equal(
        x.grad.cpu().numpy(), [[0.5, 0.0, 1.0], [0.0, 1.0, 0.0]]
    )
    np.testing.assert_array_equal(y.grad.cpu().numpy(), [1.5, 1.0, 1.0])


def test_multi_axis_extrema_split_across_the_entire_group():
    x = Tensor(
        [[[2.0, 1.0], [3.0, 0.0]], [[2.0, 2.0], [1.0, 3.0]]], device="cuda"
    ).require_grad()
    y = x.max((0, 2), keepdim=True)
    assert y.shape == (1, 2, 1)
    y.backward(Tensor([[[6.0], [8.0]]], device="cuda"))
    np.testing.assert_array_equal(
        x.grad.cpu().numpy(), [[[2.0, 0.0], [4.0, 0.0]], [[2.0, 2.0], [0.0, 4.0]]]
    )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_smooth_unary_device_gradients(dtype):
    data = np.array([0.25, 0.5, 1.0, 1.5], dtype=dtype)
    x = Tensor(data, device="cuda").require_grad()
    for name, derivative in [
        ("exp", np.exp(data)),
        ("expm1", np.exp(data)),
        ("log", 1 / data),
        ("log1p", 1 / (data + 1)),
        ("sqrt", 0.5 / np.sqrt(data)),
        ("rsqrt", -0.5 / (data * np.sqrt(data))),
        ("recip", -1 / data**2),
    ]:
        x.zero_grad()
        getattr(x, name)().sum().backward()
        assert x.grad.device == x.device
        np.testing.assert_allclose(
            x.grad.cpu().numpy(), derivative, rtol=2e-6 if dtype == "float32" else 1e-13
        )


def test_mask_and_index_view_exports():
    data = np.arange(24, dtype=np.float32).reshape((2, 3, 4))
    x = Tensor(data, device="cuda")
    mask = (x >= 11).transpose(1, 2)
    assert mask.device == x.device and mask.dtype == "uint8"
    np.testing.assert_array_equal(mask.cpu().numpy(), (data >= 11).transpose(0, 2, 1))
    np.testing.assert_array_equal(
        mask.astype("float32").cpu().numpy(), (data >= 11).transpose(0, 2, 1)
    )
    index = x.argmax(1).t()[1:]
    assert index.device == x.device and index.dtype == "int64"
    np.testing.assert_array_equal(index.cpu().numpy(), data.argmax(1).T[1:])


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_cuda_unary_linearization_and_capabilities(dtype):
    from rivet.autograd import jvp

    x = Tensor([0.25, 1.0, 2.0], dtype=dtype, device="cuda")
    direction = Tensor([0.5, -2.0, 3.0], dtype=dtype, device="cuda")
    for name in ("abs", "exp", "log", "log1p", "expm1", "sqrt", "recip", "rsqrt"):
        assert x.supports_backward(name)
        op = getattr(Tensor, name)
        _, tangent = jvp(op, x, direction)
        cpu = x.cpu().require_grad()
        op(cpu).backward(direction.cpu())
        assert tangent.device == x.device
        np.testing.assert_allclose(
            tangent.cpu().numpy(),
            cpu.grad.numpy(),
            rtol=2e-6 if dtype == "float32" else 1e-13,
        )
    for name in ("eq", "argmin", "argmax", "round_to", "trunc", "sign"):
        assert x.supports(name) and not x.supports_backward(name)


@pytest.mark.parametrize(
    "dtype",
    [
        "uint8",
        "uint32",
        "int16",
        "int32",
        "int64",
        "bfloat16",
        "float16",
        "float32",
        "float64",
    ],
)
def test_cuda_storage_types(dtype):
    device = rivet.CudaDevice()
    host = Tensor([[1, 2, 3], [4, 5, 6]], dtype=dtype)
    packed = device.upload(host.t())
    assert packed.dtype == dtype
    assert device.zeros((2, 0), dtype=dtype).to_cpu().shape == (2, 0)
    np.testing.assert_array_equal(
        packed.copy_to(device.fork()).to_cpu().astype("float32").numpy(),
        [[1, 4], [2, 5], [3, 6]],
    )
    x = host.cuda()
    assert x.dtype == dtype and x.supports("cast")
    assert x.supports("matmul") == (dtype in ("float32", "float64"))
    np.testing.assert_array_equal(
        x.t()[1:].astype("float32").cpu().numpy(), [[2, 5], [3, 6]]
    )
    ones = Tensor.ones((2, 3), dtype=dtype, device="cuda")
    assert ones.dtype == dtype
    np.testing.assert_array_equal(ones.cpu().astype("float32").numpy(), np.ones((2, 3)))


def test_cuda_flip_and_where_use_views_and_preserve_gradients():
    data = np.arange(12, dtype=np.float32).reshape(3, 4)
    x = Tensor(data, device="cuda").require_grad()
    mask = Tensor([[0, 3, 0, 1]], dtype="uint8", device="cuda")
    flipped = x.flip([0, 1])
    result = mask.where_cond(flipped, x)
    np.testing.assert_array_equal(
        result.detach().cpu().numpy(),
        np.where([[False, True, False, True]], data[::-1, ::-1], data),
    )
    result.sum().backward()
    np.testing.assert_array_equal(
        x.grad.cpu().numpy(), np.broadcast_to([2, 0, 2, 0], data.shape)
    )

    ints = Tensor([2**54 + 1, -(2**54) - 3], dtype="int64", device="cuda")
    chosen = Tensor([0, 255], dtype="uint8", device="cuda").where_cond(
        ints, ints.flip([0])
    )
    np.testing.assert_array_equal(chosen.cpu().numpy(), [-(2**54) - 3, -(2**54) - 3])
