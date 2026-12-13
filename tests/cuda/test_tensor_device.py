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
    assert x.supports("matmul") and x.supports("qr")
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
    for f in [x.numpy, x.__dlpack__, lambda: x + x.cpu()]:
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


@pytest.mark.parametrize("dtype,rtol", [("float32", 2e-5), ("float64", 1e-11)])
def test_cuda_vendor_fft_and_gemm_public_apis(dtype, rtol):
    from rivet import linalg

    cpu = Tensor(np.arange(1, 13, dtype=dtype).reshape(3, 4)).require_grad()
    gpu = cpu.detach().cuda().require_grad()
    window = Tensor([0.2, 1.0, 0.5], dtype=dtype).require_grad()
    window_gpu = window.detach().cuda().require_grad()
    expected = cpu.stft(5, 2, window, center=True, norm="ortho")
    actual = gpu.stft(5, 2, window_gpu, center=True, norm="ortho")
    assert actual.device == gpu.device
    np.testing.assert_allclose(
        actual.detach().cpu().numpy(), expected.detach().numpy(), rtol=rtol, atol=rtol
    )
    expected.square().sum().backward()
    actual.square().sum().backward()
    np.testing.assert_allclose(
        gpu.grad.cpu().numpy(), cpu.grad.numpy(), rtol=rtol, atol=rtol
    )
    np.testing.assert_allclose(
        window_gpu.grad.cpu().numpy(), window.grad.numpy(), rtol=rtol, atol=rtol
    )

    for transform in (
        lambda x: x.rfft(n=7, norm="forward"),
        lambda x: x.fft(dim=0, n=2, norm="ortho"),
        lambda x: x.rfft(n=7).irfft(n=7),
    ):
        x = cpu.detach().require_grad()
        y = x.detach().cuda().require_grad()
        ref = transform(x)
        out = transform(y)
        np.testing.assert_allclose(
            out.detach().cpu().numpy(), ref.detach().numpy(), rtol=rtol, atol=rtol
        )
        ref.square().sum().backward()
        out.square().sum().backward()
        np.testing.assert_allclose(
            y.grad.cpu().numpy(), x.grad.numpy(), rtol=rtol, atol=rtol
        )

    lhs = cpu.detach()
    rhs = lhs.t()
    seed = Tensor.ones((3, 3), dtype=dtype)
    expected = linalg.addmm(seed, lhs, rhs, alpha=0.5, beta=-2)
    actual = linalg.addmm(seed.cuda(), lhs.cuda(), rhs.cuda(), alpha=0.5, beta=-2)
    np.testing.assert_allclose(
        actual.cpu().numpy(), expected.numpy(), rtol=rtol, atol=rtol
    )


def test_cuda_cat_stack_and_constant_padding_preserve_integer_bits():
    a = Tensor([[2**54 + 1, -3], [4, 5]], dtype="int64")
    b = a.t()
    x, y = a.cuda(), b.cuda()
    for dim in (0, 1):
        np.testing.assert_array_equal(
            Tensor.cat([x, y], dim).cpu().numpy(), Tensor.cat([a, b], dim).numpy()
        )
    for dim in (0, 1, 2):
        np.testing.assert_array_equal(
            Tensor.stack([x, y], dim).cpu().numpy(), Tensor.stack([a, b], dim).numpy()
        )
    expected = b.pad_with_zeros(0, 1, 2)
    actual = x.t().pad_with_zeros(0, 1, 2)
    np.testing.assert_array_equal(actual.cpu().numpy(), expected.numpy())


def test_cuda_math_matches_cpu_and_traces_higher_derivatives():
    from rivet.autograd import grad

    sample = Tensor([0.2, 0.5, 0.8], dtype="float64")
    for name in (
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "sinh",
        "cosh",
        "tanh",
        "asinh",
        "atanh",
        "sigmoid",
        "relu",
        "softplus",
        "silu",
        "deg2rad",
        "rad2deg",
    ):
        cpu = getattr(sample, name)()
        cuda = getattr(sample.cuda(), name)()
        assert cuda.device == "cuda:0"
        np.testing.assert_allclose(
            cuda.cpu().numpy(), cpu.numpy(), atol=1e-13, rtol=1e-13
        )

    x = Tensor(0.7, dtype="float64", device="cuda")
    third = grad(grad(grad(Tensor.sin)))(x)
    assert third.device == x.device
    assert third.cpu().item() == pytest.approx(-np.cos(0.7))


def test_cuda_softmax_logsumexp_keep_nonfinite_cpu_semantics():
    data = np.array(
        [
            [np.inf, np.inf, 0],
            [-np.inf, -np.inf, -np.inf],
            [np.nan, 0, 1],
            [-1000, 0, 1000],
        ],
        dtype=np.float64,
    )
    a = Tensor(data).t()
    x = Tensor(data, device="cuda").t()
    mask = Tensor([[1, 1, 0, 1], [0, 1, 1, 1], [1, 1, 1, 0]], dtype="uint8")
    funcs = (
        lambda t, m: t.softmax(0),
        lambda t, m: t.log_softmax(0),
        lambda t, m: t.masked_softmax(m, 0),
        lambda t, m: t.log_sum_exp([0]),
    )
    for op in funcs:
        np.testing.assert_allclose(
            op(x, mask.cuda()).cpu().numpy(),
            op(a, mask).numpy(),
            equal_nan=True,
            atol=1e-14,
        )
    seed = Tensor([1.0, -2.0, 0.5], dtype="float64")
    cpu = Tensor([0.2, 0.5, 0.8], dtype="float64").require_grad()
    gpu = cpu.detach().cuda().require_grad()
    cpu.softmax(0).backward(seed)
    gpu.softmax(0).backward(seed.cuda())
    np.testing.assert_allclose(gpu.grad.cpu().numpy(), cpu.grad.numpy(), atol=1e-14)


def test_cuda_blas_vector_norms_and_dot_stay_on_device():
    from rivet import linalg

    cpu = Tensor([3.0, -4.0], dtype="float64").require_grad()
    cuda = cpu.detach().cuda().require_grad()
    assert cuda.dot(cuda).detach().cpu().item() == pytest.approx(25.0)
    assert linalg.norm_l1(cuda).detach().cpu().item() == pytest.approx(7.0)
    norm = cuda.norm()
    assert norm.device == cuda.device
    assert norm.detach().cpu().item() == pytest.approx(5.0)
    norm.backward()
    np.testing.assert_allclose(cuda.grad.cpu().numpy(), [0.6, -0.8])


def test_cuda_duplicate_indices_and_prefix_gather():
    a = Tensor(np.arange(12, dtype=np.float32).reshape(3, 4))
    t = a.cuda().require_grad()
    ids = Tensor([2, 0, 2], dtype="int32").cuda()
    y = t.index_select(ids, 0)
    np.testing.assert_array_equal(y.detach().cpu().numpy(), a.numpy()[[2, 0, 2]])
    y.sum().backward()
    np.testing.assert_array_equal(
        t.grad.cpu().numpy(), np.array([[1] * 4, [0] * 4, [2] * 4])
    )
    prefix = Tensor([[3, 1], [2, 1]], dtype="int64")
    z = a.cuda().require_grad()
    selected = z.gather(prefix.cuda(), 1)
    np.testing.assert_array_equal(selected.detach().cpu().numpy(), [[3, 1], [6, 5]])
    selected.sum().backward()
    np.testing.assert_array_equal(
        z.grad.cpu().numpy(), [[0, 1, 0, 1], [0, 1, 1, 0], [0, 0, 0, 0]]
    )
    with pytest.raises((ValueError, RuntimeError, IndexError)):
        t.index_select(Tensor([-1], dtype="int64").cuda(), 0)


@pytest.mark.parametrize(
    "name",
    [
        "erf",
        "erfc",
        "erfinv",
        "gamma",
        "lgamma",
        "gelu",
        "gelu_erf",
        "is_nan",
        "is_inf",
        "is_finite",
        "tril",
        "triu",
        "trace",
        "diag",
        "prod",
        "var",
        "std",
        "layer_norm",
        "rms_norm",
    ],
)
def test_cuda_extended_ops(name):
    x = Tensor([[0.2, 0.5], [0.7, 0.9]], dtype="float64")

    def run(t):
        if name in ("prod", "var", "std"):
            return getattr(t, name)(1)
        if name in ("layer_norm", "rms_norm"):
            return getattr(t, name)([2])
        return getattr(t, name)()

    expected = run(x)
    actual = run(x.cuda())
    assert actual.device == "cuda:0"
    np.testing.assert_allclose(
        actual.cpu().numpy(), expected.numpy(), rtol=1e-10, atol=1e-12
    )


def test_cuda_ordering_and_quantile_match_strided_cpu():
    a = Tensor(
        np.array(
            [[4, 1, 2, 2, np.nan, -1, 2], [8, 3, 4, -2, 3, 2, 7]], dtype=np.float64
        )
    )
    b = a.cuda()
    for op in (
        lambda t: t.sort_with_indices(0, True),
        lambda t: t.topk_with_indices(4, 0, True, False),
        lambda t: t.median_with_indices(0),
        lambda t: t.max_with_indices(0),
    ):
        for x, y in zip(op(a.t()), op(b.t()), strict=True):
            np.testing.assert_equal(x.numpy(), y.cpu().numpy())
    for op in (
        lambda t: t.quantile(0.35),
        lambda t: t.nan_mean(),
        lambda t: t.nan_sum(),
        lambda t: t.nan_max(),
    ):
        np.testing.assert_allclose(op(a).numpy(), op(b).cpu().numpy(), equal_nan=True)


@pytest.mark.parametrize("transpose", [False, True])
def test_cuda_grouped_conv_and_pooling(transpose):
    x = Tensor(np.arange(120, dtype=np.float64).reshape(2, 2, 5, 6) / 80)
    w = Tensor(np.arange(12, dtype=np.float64).reshape(2, 1, 2, 3) / 15)
    bias = Tensor([0.5, -0.5], dtype="float64")

    def run(t, k, b):
        if transpose:
            y = t.conv_transpose2d(
                k, b, groups=2, stride=2, dilation=(2, 1), padding=1, output_padding=1
            )
        else:
            y = t.conv2d(k, b, groups=2, stride=2, dilation=(2, 1), padding=1)
        return y, y.avg_pool2d(2, 1, 1, count_include_pad=False), y.max_pool2d(2, 1)

    a = x.detach().require_grad()
    b = x.cuda().require_grad()
    expected = run(a, w, bias)
    actual = run(b, w.cuda(), bias.cuda())
    for lhs, rhs in zip(expected, actual, strict=True):
        np.testing.assert_allclose(
            lhs.detach().numpy(), rhs.detach().cpu().numpy(), atol=1e-10
        )
    expected[0].sum().backward()
    actual[0].sum().backward()
    np.testing.assert_allclose(a.grad.numpy(), b.grad.cpu().numpy(), atol=1e-10)


@pytest.mark.parametrize(
    "name",
    [
        "eig",
        "eigh",
        "eigvalsh",
        "svd",
        "svdvals",
        "inverse",
        "solve",
        "cholesky",
        "cholesky_solve",
        "lu",
        "qr",
        "lstsq",
        "pinv",
        "matrix_exp",
        "matrix_power",
        "det",
        "slogdet",
        "symmetric_matmul",
        "triangular_matmul",
        "triangular_solve",
    ],
)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_cuda_dense_linalg(name, dtype):
    from rivet import linalg

    a = Tensor([[4.0, 1.0], [1.0, 2.0]], dtype=dtype)
    b = Tensor([[3.0, 1.0], [2.0, 5.0]], dtype=dtype)

    def run(x, y):
        fn = getattr(linalg, name)
        if name in (
            "lstsq",
            "solve",
            "cholesky_solve",
            "symmetric_matmul",
            "triangular_matmul",
            "triangular_solve",
        ):
            return fn(x, y)
        if name == "matrix_power":
            return fn(x, -2)
        return fn(x)

    def parts(result):
        return result if isinstance(result, tuple) else (result,)

    for expected, actual in zip(
        parts(run(a, b)), parts(run(a.cuda(), b.cuda())), strict=True
    ):
        assert actual.device == "cuda:0"
        np.testing.assert_allclose(
            actual.cpu().numpy(), expected.numpy(), rtol=1e-5, atol=1e-6
        )


@pytest.mark.parametrize(
    "operation",
    [
        lambda x: x.unique_with_counts(),
        lambda x: x.histogram(4),
        lambda x: x.cumsum(1),
        lambda x: x.cummax(0),
        lambda x: x.cummin(1),
        lambda x: x.cumprod(1),
        lambda x: x.vector_norm(1),
        lambda x: x.normalize(0),
        lambda x: x.cosine_similarity(x, 1),
        lambda x: x.digamma(),
        lambda x: x.polygamma(2),
        lambda x: x.log_ndtr(),
        lambda x: x.beta(x),
        lambda x: x.betainc(2.0, 3.0),
        lambda x: x.bessel_jn(2),
        lambda x: x.bessel_yn(1),
        lambda x: x.zeta(2.0),
        lambda x: x.argwhere(),
        lambda x: x.quantize_dynamic(0),
        lambda x: x.powi(3),
        lambda x: x.powf(-1.2),
        lambda x: x.atan2(x),
        lambda x: x.hypot(x),
        lambda x: x.fmod(0.3),
        lambda x: x.floor_divide(0.3),
        lambda x: x.remainder(0.3),
    ],
)
def test_cuda_math_and_counts(operation):
    x = Tensor([[0.25, 0.5, 0.25], [0.125, 0.625, 0.875]], dtype="float64")

    def parts(y):
        return y if isinstance(y, tuple) else (y,)

    for expected, actual in zip(
        parts(operation(x)), parts(operation(x.cuda())), strict=True
    ):
        assert actual.device == "cuda:0"
        np.testing.assert_allclose(
            actual.cpu().numpy(), expected.numpy(), rtol=1e-10, atol=1e-12
        )


@pytest.mark.parametrize("mode", ["nearest", "bilinear"])
@pytest.mark.parametrize("padding", ["zeros", "border", "reflection"])
def test_cuda_grid_sampling(mode, padding):
    x = Tensor(np.arange(24, dtype=np.float64).reshape(1, 2, 3, 4))
    grid = Tensor(
        [[[[-0.4, 0.2], [1.1, -0.5]], [[0.0, 0.0], [-2.5, 1.5]]]], dtype="float64"
    )
    expected = x.grid_sample_2d(grid, mode=mode, padding_mode=padding)
    actual = x.cuda().grid_sample_2d(grid.cuda(), mode=mode, padding_mode=padding)
    np.testing.assert_allclose(actual.cpu().numpy(), expected.numpy(), atol=1e-12)


@pytest.mark.parametrize(
    "factory",
    [
        lambda device: Tensor.eye(4, device=device),
        lambda device: Tensor.linspace(0.0, 1.0, 6, device=device),
        lambda device: Tensor.logspace(0.0, 1.0, 6, device=device),
        lambda device: Tensor.arange(6, device=device),
        lambda device: Tensor.full((3, 4), 7, device=device),
        lambda device: Tensor.tril_mask((3, 4), device=device),
        lambda device: Tensor.triu_mask((3, 4), device=device),
        lambda device: Tensor.rand((2, 4), seed=12, device=device),
        lambda device: Tensor.randn((2, 4), seed=12, device=device),
        lambda device: Tensor.randperm(9, seed=12, device=device),
    ],
)
def test_cuda_factory_device(factory):
    result = factory("cuda")
    assert result.device == "cuda:0"
    np.testing.assert_array_equal(result.cpu().numpy(), factory("cpu").numpy())


def test_cuda_non_symmetric_eig():
    from rivet import linalg

    for data in (
        [[4.0, 2.0], [1.0, 3.0]],
        [[2.0, 1.0, 0.0], [0.0, 4.0, 1.0], [0.0, 0.0, 6.0]],
    ):
        matrix = Tensor(data, dtype="float64", device="cuda")
        w, v = linalg.eig(matrix)
        np.testing.assert_allclose(
            (matrix @ v).cpu().numpy(), (v * w).cpu().numpy(), atol=1e-10
        )


def test_cuda_sparse_sampling_and_quantization():
    from rivet import linalg

    def run(device):
        x = Tensor([[0.5, 0.0, 0.2], [0.0, 1.0, 0.3]], device=device, dtype="float64")
        ids = Tensor([[1, 0], [0, 2]], device=device, dtype="int64")
        values = Tensor([2.0, 4.0], dtype="float64", device=device)
        c = Tensor([0, 1], dtype="int64", device=device)
        p = Tensor([0, 1, 2], dtype="int64", device=device)
        return (
            x.gather_nd(ids),
            x.scatter_nd(ids, values),
            x.mask_select(x > 0.0),
            x.quantize(0.1, 2),
            x.categorical(seed=50),
            x.multinomial(2, seed=4),
            linalg.sparse_solve(values, c, p, values),
        )

    for expected, actual in zip(run("cpu"), run("cuda"), strict=True):
        np.testing.assert_allclose(actual.cpu().numpy(), expected.numpy())


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_cuda_composed_ops(dtype):
    from rivet import linalg

    def run(device):
        x = Tensor([[4.0, 1.0], [2.0, 5.0]], dtype=dtype, device=device)
        y = Tensor([1.0, 2.0], dtype=dtype, device=device)
        ids = Tensor([1, 0], dtype="int64", device=device)
        m = x > 2
        yield x.repeat_interleave(ids, 0)
        yield x[ids, ids]
        yield x.slice_fill((slice(None), 0), 0.5)
        yield x.slice_assign((slice(None), 1), y)
        yield x.select_assign(ids, x)
        yield x.take(ids)
        yield x.embedding(ids)
        yield x.pad([(1, 1), (1, 1)], "reflect")
        yield x.pad_with_same(0, 2, 1)
        yield x.pad([(4, 3)], "circular")
        yield Tensor.pad_sequence([y, y[:1]], padding_side="left")
        yield Tensor.stack_padded([y, y[:1]], (3,), 0.0)
        yield x.masked_mean(m, 0)
        yield x.masked_sum(m, 1)
        yield x.is_close(x)
        yield x.nan_to_num()
        yield x.cov(0)
        yield x.tensordot(x, 1)
        yield Tensor.einsum("ij,jk->ik", [x, x])
        yield linalg.gram_update(x, x)
        yield linalg.symmetric_rank1_update(x, y)
        yield linalg.symmetric_rank2_update(x, y, y)
        yield linalg.symmetric_rank2k_update(x, x, x)
        yield linalg.matrix_copy(x, transpose=True, alpha=2.0)
        yield linalg.triangular_mv(x, y)
        yield linalg.symmetric_mv(x, y)
        yield linalg.batch_triangular_solve(x, x)
        yield linalg.batch_triangular_solve_vector(x, y)
        yield x.unsqueeze(0).adaptive_avg_pool2d((2, 3))
        yield x.unsqueeze(0).adaptive_max_pool2d((3, 2))
        yield x.unsqueeze(0).interpolate2d((3, 4), mode="bilinear")
        yield x.unsqueeze(0).interpolate2d((3, 4), mode="nearest")
        yield x.interpolate1d(4, mode="linear")
        yield x.conv1d(x.unsqueeze(0))
        yield x.conv_transpose1d(x.unsqueeze(1))
        yield x.reshape((4, 1)).fold2d((2, 2), (2, 2))

    for cpu, gpu in zip(run("cpu"), run("cuda"), strict=True):
        assert gpu.device == "cuda:0"
        np.testing.assert_allclose(cpu.numpy(), gpu.cpu().numpy(), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    "op",
    [
        lambda t: t.erf(),
        lambda t: t.erfc(),
        lambda t: t.erfinv(),
        lambda t: t.gamma(),
        lambda t: t.lgamma(),
        lambda t: t.digamma(),
        lambda t: t.atan2(t + 0.3),
        lambda t: t.hypot(t + 0.2),
        lambda t: t.powf(1.5),
        lambda t: t.gelu_erf(),
    ],
)
def test_cuda_math_gradient(op):
    cpu = Tensor([0.1, 0.4, 0.7], dtype="float64").require_grad()
    gpu = cpu.detach().cuda().require_grad()
    op(cpu).sum().backward()
    op(gpu).sum().backward()
    np.testing.assert_allclose(
        gpu.grad.cpu().numpy(), cpu.grad.numpy(), rtol=1e-9, atol=1e-10
    )
