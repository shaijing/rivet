"""PJRT integration tests. Enable cuda-13 for GPU coverage."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import rivet as rv


def test_cpu_compile_and_reuse():
    client = rv.XlaClient.cpu()
    assert client.platform_name.lower() == "cpu"
    x = rv.Tensor.from_numpy(np.arange(6, dtype=np.float32).reshape(3, 2)).t()
    w = rv.Tensor.ones((3, 4))
    bias = rv.Tensor.ones((4,))

    def forward(x, w):
        y = (x @ w + bias).gelu()
        return y, y.sum(-1, keepdim=True), y

    p = rv.make_ir(forward, [x, w])
    exe = client.compile(p)
    assert isinstance(exe, rv.XlaExecutable)
    assert (exe.inputs, exe.outputs) == (p.inputs, p.outputs)
    del p, client
    with ThreadPoolExecutor(max_workers=2) as pool:
        xs = [x, x * -0.5, x + 1]
        for t, ys in zip(xs, pool.map(lambda v: exe(v, w), xs), strict=True):
            assert isinstance(ys, tuple)
            for y, expected in zip(ys, forward(t, w), strict=True):
                np.testing.assert_allclose(y.numpy(), expected.numpy(), atol=1e-5)


def test_frozen_derivatives():
    x = rv.Tensor(0.4, dtype="float64")

    def f(t):
        return t.sin().square() + t * 2.5

    def derivatives(t):
        v = rv.Tensor(1.0, dtype="float64")
        return [rv.grad(f, t), rv.jvp(f, t, v)[1], rv.jet(f, t, [v, None])[1][1]]

    frozen = rv.make_ir(derivatives, x).freeze()
    exe = rv.XlaClient.cpu().compile_frozen(frozen)
    ys = exe.run([x])
    assert isinstance(ys, list)
    for actual, expected in zip(ys, derivatives(x), strict=True):
        np.testing.assert_allclose(actual.numpy(), expected.numpy())


@pytest.mark.parametrize(
    "dtype",
    [
        "uint8",
        "uint32",
        "int16",
        "int32",
        "int64",
        "float16",
        "bfloat16",
        "float32",
        "float64",
    ],
)
def test_cpu_buffer_types(dtype):
    x = rv.Tensor([[1, 2, 3], [4, 5, 6]], dtype=dtype)
    exe = rv.XlaClient.cpu().compile(rv.make_ir(lambda x: x.t(), x).freeze())
    y = exe(x)
    assert y.shape == (3, 2) and y.dtype == x.dtype
    np.testing.assert_array_equal(y.astype("float32").numpy(), [[1, 4], [2, 5], [3, 6]])


def test_input_validation_and_empty_tensors():
    client = rv.XlaClient.cpu()
    x = rv.Tensor.ones((0, 3))
    exe = client.compile(rv.make_ir(lambda x: x + 1.5, x))
    assert exe(x).shape == x.shape
    with pytest.raises(ValueError, match="expected 1 inputs"):
        exe()
    with pytest.raises(ValueError, match="input 0"):
        exe(rv.Tensor.ones((0, 3), dtype="float64"))
    with pytest.raises(ValueError, match="input 0"):
        exe(rv.Tensor.ones((3, 0)))
    replayed = rv.make_ir(exe, x)
    assert replayed.outputs == exe.outputs
    assert client.compile(replayed)(x).shape == x.shape
    ints = x.astype("int32")
    quotient = client.compile(rv.make_ir(lambda t: t.floor_divide(t), ints))(ints)
    assert quotient.shape == ints.shape and quotient.dtype == ints.dtype


def test_constant_only_program():
    x = rv.Tensor(2**55 + 7, dtype="int64")
    exe = rv.XlaClient.cpu().compile(rv.make_ir(lambda: x, []))
    assert exe().numpy() == 2**55 + 7


def cuda_client():
    if not rv.XlaClient.cuda_device_count():
        pytest.skip("requires a PJRT CUDA device")
    client = rv.XlaClient.cuda()
    assert client.platform_name.lower() == "cuda"
    return client


def test_cuda_13():
    client = cuda_client()
    with pytest.raises(ValueError, match="not addressable"):
        rv.XlaClient.cuda(99999)
    x = rv.Tensor.from_numpy(np.linspace(-1, 1, 12, dtype=np.float32).reshape(4, 3))
    w = rv.Tensor.ones((4, 5))
    bias = rv.Tensor.ones((5,))

    def f(t, weight):
        y = (t.t() @ weight + bias).gelu()
        return y, y.sum(-1)

    expected = f(x, w)
    text = rv.make_ir(f, [x, w]).stablehlo_ir()
    for result, ref in zip(client.compile_stablehlo(text)(x, w), expected, strict=True):
        np.testing.assert_allclose(result.numpy(), ref.numpy(), atol=2e-5)
    for on_gpu in (False, True) if rv.cuda.is_available() else (False,):
        if on_gpu:
            x, w, bias = x.cuda(), w.cuda(), bias.cuda()
        program = rv.make_ir(f, [x, w])
        if on_gpu:
            with pytest.raises(ValueError, match="CPU"):
                rv.XlaClient.cpu().compile(program)
        exe = client.compile(program)
        for y, z in zip(exe(x, w), expected, strict=True):
            assert y.device == x.device
            np.testing.assert_allclose(y.cpu().numpy(), z.numpy(), atol=2e-5)


def test_compile_standalone_stablehlo():
    text = """
    module {
      func.func @main(%a: tensor<2x3xf32>, %b: tensor<2x3xf32>) -> tensor<2x3xf32> {
        %v = stablehlo.subtract %a, %b : tensor<2x3xf32>
        return %v : tensor<2x3xf32>
      }
    }
    """
    client = rv.XlaClient.cpu()
    exe = client.compile_stablehlo(text)
    a = rv.Tensor.from_numpy(np.arange(6, dtype=np.float32).reshape(3, 2)).t()
    b = rv.Tensor.ones((2, 3))
    assert exe.inputs == [a.spec(), b.spec()] and exe.outputs == [a.spec()]
    np.testing.assert_array_equal(exe(a, b).numpy(), a.numpy() - 1)
    np.testing.assert_array_equal(exe.run(b, a).numpy(), 1 - a.numpy())
    with pytest.raises(ValueError, match="input 1"):
        exe(a, b.astype("int32"))
    with pytest.raises(RuntimeError, match="PJRT"):
        client.compile_stablehlo("invalid mlir")


def test_stablehlo_roundtrip():
    x = rv.Tensor([1, -2, 3], dtype="int32")
    p = rv.make_ir(lambda x: [x, x.square(), x.astype("float64")], x)
    exe = rv.XlaClient.cpu().compile_stablehlo(p.stablehlo_ir())
    assert exe.inputs == p.inputs and exe.outputs == p.outputs
    ys = exe(x)
    assert isinstance(ys, tuple)
    for y, expected in zip(ys, p(x), strict=True):
        np.testing.assert_array_equal(y.numpy(), expected.numpy())


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
def test_compiled_loss_and_gradient(platform):
    # Same inputs as crates/rivet-xla/tests/end_to_end.rs.
    client = rv.XlaClient.cpu() if platform == "cpu" else cuda_client()
    w = rv.Tensor([[1, 2], [-1, 0], [0.5, -1]], dtype="float32")
    x = rv.Tensor([[1, 2, 3], [-2, 1, 0]], dtype="float32")

    def forward(t):
        return rv.value_and_grad(lambda v: (v @ w).square().sum(), t)

    program = rv.make_ir(forward, x)
    executables = [
        client.compile(program),
        client.compile_frozen(program.freeze()),
        client.compile_stablehlo(program.stablehlo_ir()),
    ]
    del program
    for t in (x, -x):
        # Independent analytic reference for the squared Frobenius norm.
        product = t.numpy() @ w.numpy()
        expected = (np.square(product).sum(), 2 * product @ w.numpy().T)
        for fn in (forward, *executables):
            actual = fn(t)
            assert isinstance(actual, tuple)
            for y, ref in zip(actual, expected, strict=True):
                assert y.numpy().dtype == ref.dtype
                np.testing.assert_array_equal(y.numpy(), ref)


def test_jit_specialization_and_cache_clear():
    client = rv.XlaClient.cpu()
    traces = []

    @client.jit
    def f(x):
        assert x.is_abstract and x.trace_frame.kind == "jit"
        traces.append(x.spec())
        return x.square() if x.shape == (2, 2) else [x.sin()]

    x = rv.Tensor([[1, 2], [3, 4]], dtype="float32")
    for t in [x, x.t(), x + 1, x.astype("float64")]:
        np.testing.assert_array_equal(f(t).numpy(), np.square(t.numpy()))
    for t in [x.reshape((4,)), x.reshape((4,))]:
        (y,) = f(t)
        np.testing.assert_allclose(y.numpy(), np.sin(t.numpy()), atol=1e-6)
    info = f.cache_info()
    assert (info.hits, info.misses, info.size) == (3, 3, 3)
    # Transpose and reshape each specialize a physical signature without retracing.
    assert len(traces) == 3
    assert (client.cache_info().misses, client.cache_info().hits) == (5, 1)
    f.clear_cache()
    assert f.cache_info().size == 0
    f(x)
    assert client.cache_info().hits == 2 and len(traces) == 4
    client.clear_cache()
    assert client.cache_info().size == 0
    f(x)
    assert client.cache_info().misses == 0


def test_jit_nested_transforms():
    x = rv.Tensor(2.0, dtype="float64")
    v = rv.Tensor(1.0, dtype="float64")

    @rv.jit
    def square(t):
        return t.square()

    @rv.jit
    def derivative(t):
        return rv.grad(square, t)

    assert rv.grad(square, x).numpy() == 4
    assert rv.jvp(square, x, v)[1].numpy() == 4
    assert rv.jet(square, x, [v, None])[1][1].numpy() == 2
    assert derivative(x).numpy() == 4
    assert rv.grad(derivative, x).numpy() == 2
    assert rv.make_ir(square, x)(x).numpy() == 4
    assert square(x).numpy() == 4
    assert square.cache_info().misses == 1


def test_jit_concurrent_and_errors():
    import time

    seen = []

    @rv.jit
    def f(x):
        seen.append(x.shape)
        if len(seen) == 1:
            raise LookupError("trace failed")
        time.sleep(0.03)
        return x.square()

    x = rv.Tensor.ones((3,))
    with pytest.raises(LookupError, match="trace failed"):
        f(x)
    assert f.cache_info().size == rv.TransformContext.depth() == 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(f, [x * i for i in range(4)]))
    for i, y in enumerate(results):
        np.testing.assert_array_equal(y.numpy(), np.full(3, i * i))
    assert len(seen) == 2 and f.cache_info().hits == 3

    @rv.jit
    def recur(t):
        return recur(t)

    with pytest.raises(RuntimeError, match="recursive"):
        recur(x)
    with pytest.raises(RuntimeError, match="side effects"):
        rv.jit(lambda t: t.rand_like())(x)
    assert rv.TransformContext.depth() == 0


def test_jit_cuda():
    client = cuda_client()

    @client.jit
    def f(x):
        return x.square().sum()

    x = rv.Tensor.ones((4,))
    inputs = [x]
    if rv.cuda.is_available():
        inputs.extend([x.cuda(), (x * 2).cuda()])
    for t in inputs:
        y = f(t)
        assert y.device == t.device
        assert y.cpu().numpy() == t.cpu().square().sum().numpy()
    buf = f.run_buffers(client.put(x))
    assert buf.device == "cuda:0"
    assert buf.to_tensor().numpy() == 4
    assert f.cache_info().size == len({t.device for t in inputs})
    assert client.cache_info().misses == 1
    assert client.cache_info().hits == f.cache_info().size - 1


def test_jit_captures_and_compilation_failure():
    client = rv.XlaClient.cpu()
    x = rv.Tensor.ones((2,))
    bias = x

    @client.jit
    def add(t):
        return t + bias

    np.testing.assert_array_equal(add(x).numpy(), [2, 2])
    bias = x * 3
    np.testing.assert_array_equal(add(x).numpy(), [2, 2])
    add.clear_cache()
    np.testing.assert_array_equal(add(x).numpy(), [4, 4])
    assert client.cache_info().misses == 2
    for _ in range(2):
        with pytest.raises(RuntimeError, match="PJRT"):
            client.compile_stablehlo("invalid mlir")
    info = client.cache_info()
    assert (info.size, info.misses, info.hits) == (2, 4, 0)


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
def test_resident_buffers(platform):
    client = rv.XlaClient.cpu() if platform == "cpu" else cuda_client()
    device = "cpu" if platform == "cpu" else "cuda:0"
    x = rv.Tensor.from_numpy(np.arange(6, dtype=np.float32).reshape(3, 2)).t()
    pair = client.compile(rv.make_ir(lambda a, b: (a + b, a.square()), [x, x]))
    buf = client.put(x)
    assert isinstance(buf, rv.XlaBuffer)
    assert (buf.shape, buf.dtype, buf.device) == (x.shape, x.dtype, device)
    assert buf.spec() == {**x.spec(), "device": device}
    with pytest.raises(TypeError):
        pair.run_buffers(x)
    a, b = pair.run_buffers(buf, buf)
    assert a.device == b.device == device
    f = client.jit(lambda a, b: [a + b, a - b])
    results = f.run_buffers([a, b])
    assert isinstance(results, list)
    assert all(y.device == device for y in results)
    f.run_buffers(b, a)
    assert f.cache_info().hits == 1
    with pytest.raises(ValueError, match="buffer input 1"):
        pair.run_buffers(buf, client.put(x.astype("int32")))
    if platform == "cuda":
        with pytest.raises(ValueError, match="buffer input 0"):
            pair.run_buffers(rv.XlaClient.cpu().put(x), buf)
        if rv.cuda.is_available():
            np.testing.assert_array_equal(
                client.put(x.cuda()).to_tensor().numpy(), x.numpy()
            )
    del client, pair, f, a, b
    np.testing.assert_array_equal(buf.to_tensor().numpy(), x.numpy())
    for y, expected in zip(
        results,
        (2 * x.numpy() + x.numpy() ** 2, 2 * x.numpy() - x.numpy() ** 2),
        strict=True,
    ):
        assert y.to_tensor().device == "cpu"
        np.testing.assert_array_equal(y.to_tensor().numpy(), expected)


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
def test_pjrt_bytes(platform):
    client = rv.XlaClient.cpu() if platform == "cpu" else cuda_client()
    x = np.array([-2, 3], dtype=np.int32)
    exe = client.compile_stablehlo("""
        module {
          func.func @main(%x: tensor<2xi32>) -> tensor<2xi32> {
            %y = stablehlo.add %x, %x : tensor<2xi32>
            return %y : tensor<2xi32>
          }
        }
    """)
    buf = client.put_bytes(x.tobytes(), x.shape, "int32")
    assert buf.device == client.device
    assert exe.run_buffers(buf).to_bytes() == (2 * x).tobytes()
    assert buf.to_bytes() == x.tobytes()
    with pytest.raises(ValueError, match="expected 8 host bytes"):
        client.put_bytes(b"abc", x.shape, "int32")


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
def test_xla_tensor_storage(platform):
    client = rv.XlaClient.cpu() if platform == "cpu" else cuda_client()
    device = client.device
    x = rv.Tensor([[1, 2], [3, 4]], dtype="float32", device=device)
    assert x.device == device
    assert client.device == x.device
    assert x.device_index == (None if platform == "cpu" else 0)
    assert x.same_device(x.to_device(device))
    assert x.same_storage(client.put(x).to_device_tensor()) == (platform == "cuda")
    assert x.same_storage(x.to_pjrt_buffer().to_device_tensor())
    assert not x.same_storage(x.copy_to(device))
    host = x.cpu()
    assert host.is_host_accessible
    assert x.is_host_accessible == (platform == "cpu")
    assert x.storage_layout == ("strided" if platform == "cpu" else "opaque")
    assert x.is_provably_non_overlapping()
    assert x.supports_exclusive() == (platform == "cpu")
    if platform == "cpu":
        y = rv.ExclusiveTensor(x)
        assert y.storage_layout == "strided"
        y.scale(alpha=2)
        np.testing.assert_array_equal(y.into_tensor().cpu().numpy(), host.numpy() * 2)
        np.testing.assert_array_equal(x.cpu().numpy(), host.numpy())
    else:
        with pytest.raises(ValueError, match="host-accessible CPU"):
            rv.ExclusiveTensor(x)
    assert host.storage_layout == "strided"
    assert host.supports_exclusive()
    assert rv.ExclusiveTensor(host).storage_layout == "strided"
    repeated = host.narrow(0, 0, 1).broadcast_to((3, 2))
    assert not repeated.is_provably_non_overlapping()
    assert not repeated.supports_exclusive()
    assert x.same_device(host) == (platform == "cpu")
    np.testing.assert_array_equal(x.t().cpu().numpy(), host.numpy().T)
    if platform == "cuda":
        with pytest.raises(ValueError):
            x.__dlpack_device__()
    else:
        assert x.__dlpack_device__() == (1, 0)

    square = client.jit(lambda t: t.square())
    y = square(x)
    z = square(y)
    assert (y.device, z.device) == (device, device)
    assert square.cache_info().hits == 1
    np.testing.assert_array_equal(z.cpu().numpy(), host.numpy() ** 4)
    np.testing.assert_array_equal(square(x.t()).cpu().numpy(), host.numpy().T ** 2)
    assert square(host).device == "cpu"
    assert square.cache_info().size == (1 if platform == "cpu" else 2)
    view = x.narrow(0, 1, 1).broadcast_to((3, 2))
    expected = np.tile(host.numpy()[1], (3, 1))
    for packed in [
        client.put(view).to_device_tensor(),
        view.to_pjrt_buffer().to_device_tensor(),
        view.force_contiguous(),
        view.astype("float64"),
    ]:
        assert packed.device == device
        assert packed.is_contiguous()
        np.testing.assert_array_equal(packed.cpu().numpy(), expected)
    np.testing.assert_array_equal(square(view).cpu().numpy(), expected**2)


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
def test_xla_primitive_dispatch(platform):
    client = rv.XlaClient.cpu() if platform == "cpu" else cuda_client()
    a = np.arange(1, 7, dtype=np.float32).reshape(2, 3)
    x = rv.Tensor.from_numpy(a).to_device(client.device)
    assert x.supports("matmul") and x.supports("sum_dims")
    assert not x.supports("exp", "int32")
    assert x.supports("cumsum")
    assert x.t().same_storage(x)
    for y, expected in [
        (x @ x.t(), a @ a.T),
        ((x + x[0]).square(), (a + a[0]) ** 2),
        (x.sum(0), a.sum(0)),
        (x.sum(1, keepdim=True), a.sum(1, keepdims=True)),
        (x.t() * 2.0, a.T * 2),
        (x.t() * 3.0, a.T * 3),
        (x.sin(), np.sin(a)),
        (rv.grad(lambda t: t.square().sum(), x), 2 * a),
        (rv.jvp(lambda t: t.square(), x, x)[1], 2 * a**2),
    ]:
        assert y.device == x.device
        np.testing.assert_allclose(y.cpu().numpy(), expected, rtol=1e-5)
    np.testing.assert_array_equal(x.flip([0]).cpu().numpy(), a[::-1])
    mapped = rv.vmap(rv.jit(lambda row: row.flip([0])))(x)
    assert mapped.device == x.device
    np.testing.assert_array_equal(mapped.cpu().numpy(), a[:, ::-1])
    if platform == "cpu":
        np.testing.assert_array_equal((x + x.cpu()).numpy(), 2 * a)
    else:
        with pytest.raises((RuntimeError, ValueError), match="device"):
            x + x.cpu()


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
def test_single_primitive_cache(platform):
    client = rv.XlaClient.cpu() if platform == "cpu" else cuda_client()
    device = client.device
    x = rv.Tensor([[1.0, 2.0], [3.0, 4.0]], dtype="float32", device=device)
    info = rv.XlaClient.primitive_cache_info
    rv.XlaClient.clear_primitive_cache()
    y = x.square()
    assert (info().misses, info().hits, info().size) == (1, 0, 1)
    np.testing.assert_array_equal(y.t().square().cpu().numpy(), [[1, 81], [16, 256]])
    layouts = int(platform == "cpu")
    assert (info().misses, info().hits) == (1 + layouts, 1 - layouts)
    x.reshape((4,)).square()
    x.astype("float64").square()
    x.sum(0)
    x.sum(1)
    x.sum(1, keepdim=True)
    positive = x * 0.0
    negative = x * -0.0
    assert not np.signbit(positive.cpu().numpy()).any()
    assert np.signbit(negative.cpu().numpy()).all()
    # Signed zeros are distinct data values on the same scalar ABI.
    expected = 7 + layouts
    assert (info().misses, info().hits, info().size) == (
        expected,
        2 - layouts,
        expected,
    )
    client.clear_cache()
    assert info().size == expected
    rv.XlaClient.clear_primitive_cache()
    assert (info().misses, info().hits, info().size) == (0, 0, 0)
    np.testing.assert_array_equal(y.cpu().numpy(), [[1, 4], [9, 16]])


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
def test_default_jit_follows_pjrt_tensors(platform):
    client = rv.XlaClient.cpu() if platform == "cpu" else cuda_client()
    host = rv.Tensor([[1.0, 2.0], [3.0, 4.0]], dtype="float32")
    x = host.to_device(client.device)
    traces = []

    @rv.jit
    def pair(t):
        traces.append(t.device)
        return [t.square(), t.sum()]

    assert pair(host)[0].device == "cpu"
    y, total = pair(x)
    assert y.device == total.device == x.device
    assert total.cpu().numpy() == 10
    z, _ = pair(y.t())
    assert z.device == x.device
    np.testing.assert_array_equal(z.cpu().numpy(), [[1, 81], [16, 256]])
    buffers = pair.run_buffers(x.to_pjrt_buffer())
    assert buffers[0].device == buffers[1].device == x.device
    assert traces == (["cpu"] if platform == "cpu" else ["cpu", x.device])
    assert pair.cache_info().hits == (3 if platform == "cpu" else 2)

    @rv.jit
    def energy(t):
        return pair(t)[1] + pair(t)[0].sum()

    dx = rv.grad(energy, x)
    assert dx.device == x.device
    np.testing.assert_array_equal(dx.cpu().numpy(), 2 * host.numpy() + 1)
    assert energy(x).cpu().numpy() == 40
    pair.clear_cache()
    np.testing.assert_array_equal(y.cpu().numpy(), host.numpy() ** 2)


def test_jit_rejects_conflicting_resident_targets_before_trace():
    client = cuda_client()
    cpu = rv.Tensor.ones((2,), device="cpu")
    gpu = cpu.to_device(client.device)

    def unexpected(*args):
        pytest.fail("unexpected trace")

    for f, args in [
        (rv.XlaClient.cpu().jit(unexpected), (gpu,)),
    ]:
        with pytest.raises(ValueError, match="device"):
            f(*args)
        assert f.cache_info().misses == 0


def test_xla_direct_primitive_coverage():
    x = rv.Tensor(1.0, device="cpu")
    # Tensor IR replay is backend-independent. Keep the existing XLA coverage
    # as a minimum without requiring every new dialect op to have a lowering.
    # fmt: off
    required = (
        "matmul", "log_sum_exp", "exp", "log", "log1p", "expm1", "sqrt", "recip",
        "rsqrt", "norm", "dot", "mv", "pow", "powf", "elu", "copy", "cast", "sum",
        "where_cond", "minimum", "maximum", "square", "floor", "ceil", "round", "trunc",
        "sign", "mean", "min", "max", "var", "std", "var_mean", "std_mean", "prod",
        "cumsum", "cumprod", "cummin", "cummax", "full_like", "relu", "remainder",
        "fmod", "floor_divide", "powi", "bitwise_and", "bitwise_or", "bitwise_xor",
        "bitwise_not", "bitwise_left_shift", "bitwise_right_shift", "softmax",
        "log_softmax", "masked_softmax", "sigmoid", "sin", "cos", "tan", "asin", "acos",
        "atan", "atan2", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "hypot",
        "erf", "deg2rad", "rad2deg", "silu", "gelu", "gelu_erf", "leaky_relu",
        "softplus", "tril", "triu", "add", "sub", "mul", "div", "neg", "abs", "affine",
        "eq", "ne", "lt", "le", "gt", "ge", "argmin", "argmax", "add_scalar",
        "sub_scalar", "mul_scalar", "div_scalar", "minimum_scalar", "maximum_scalar",
        "eq_scalar", "ne_scalar", "lt_scalar", "le_scalar", "gt_scalar", "ge_scalar",
        "remainder_scalar", "fmod_scalar", "floor_divide_scalar", "broadcast_add",
        "broadcast_sub", "broadcast_mul", "broadcast_div", "broadcast_minimum",
        "broadcast_maximum", "sum_all", "sum_keepdim", "min_all", "min_keepdim",
        "max_all", "max_keepdim", "mean_all", "mean_keepdim", "mean_dims",
        "argmin_keepdim", "argmax_keepdim", "prod_all", "prod_dims", "prod_keepdim",
        "std_dims", "std_keepdim", "std_mean_dims", "var_dims", "var_keepdim",
        "var_mean_dims", "zeros_like", "ones_like", "narrow", "squeeze", "unsqueeze",
        "transpose", "permute", "t", "broadcast_as", "broadcast_left", "flatten",
        "flatten_all", "flatten_from", "flatten_to", "view", "view_infer", "reshape",
        "reshape_infer", "contiguous", "force_contiguous", "pad_with_zeros",
        "broadcast_pow", "broadcast_matmul", "atan2_scalar", "hypot_scalar",
        "log_sum_exp_dims", "log_sum_exp_keepdim", "bitwise_and_scalar",
        "bitwise_or_scalar", "bitwise_xor_scalar", "bitwise_left_shift_scalar",
        "bitwise_right_shift_scalar", "triangular_solve",
        "triangular_solve_with_options", "batch_triangular_solve",
        "batch_triangular_solve_vector", "sum_dims", "min_dims", "max_dims", "cholesky",
        "qr", "svd", "eigh", "lu",
    )
    # fmt: on
    assert not [name for name in required if not x.supported_dtypes(name)]
    assert all(rv.Primitive(name).ir_kind == "direct" for name in required)


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
def test_xla_extended_lowerings(platform):
    import math

    client = rv.XlaClient.cpu() if platform == "cpu" else cuda_client()

    def compare(fn, *inputs):
        host = tuple(rv.Tensor.from_numpy(x) for x in inputs)
        xs = tuple(x.to_device(client.device) for x in host)
        expected = fn(*host)
        for results in (fn(*xs), client.jit(fn)(*xs)):
            for y, ref in zip(results, expected, strict=True):
                assert y.device == client.device
                assert y.dtype == ref.dtype
                np.testing.assert_allclose(
                    y.cpu().numpy(), ref.numpy(), rtol=1e-12, atol=1e-14
                )

    compare(
        lambda t: (*t.cummax(1), *t.cummin(1), t.argmax(1), t.argmin(1)),
        np.array([[3.0, 3.0, -1.0, 4.0, 4.0], [1.0, np.nan, 5.0, np.nan, 2.0]]),
    )
    compare(
        lambda t: (
            *t.var_mean(1, correction=0, keepdim=True),
            *t.var_mean(1, correction=1, keepdim=True),
            *t.std_mean(0),
        ),
        np.arange(15, dtype=np.float64).reshape(3, 5),
    )
    compare(
        lambda t, m: (t.masked_softmax(m, 1), t.softmax(1), t.log_softmax(1)),
        np.array([[np.inf, 1.0, np.inf], [-np.inf] * 3, [np.nan, 2.0, 3.0]]),
        np.array([[1, 0, 2], [0, 0, 0], [0, 1, 1]], dtype=np.uint8),
    )
    compare(lambda t: (t.cumsum(1), *t.cummax(1)), np.empty((3, 0), dtype=np.float32))
    for dtype in (np.int32, np.uint32):
        compare(
            lambda t: (t.bitwise_right_shift(2), t.cumsum(0), t > 5),
            np.array([np.iinfo(dtype).max, np.iinfo(dtype).min, 4], dtype=dtype),
        )

    compare(
        lambda t, p: (t.powi(p),),
        np.array([-1.0, -1.0], dtype=np.float32),
        np.array([16777217, -16777217], dtype=np.int32),
    )
    compare(
        lambda t: (
            t.zeros_like(),
            t.ones_like(),
            t.full_like(2.5),
            rv.grad(lambda x: x.relu().sum(), t),
            rv.grad(lambda x: x.erf().sum(), t),
            rv.grad(lambda x: x.var(0), t),
        ),
        np.array([-1.0, 0.25, 2.0]),
    )

    data = np.array([-10.0, -6.0, -2.0, -0.01, 0.0, 1.0, 4.0, 10.0])
    x = rv.Tensor.from_numpy(data).to_device(client.device)
    erf, gelu = client.jit(lambda t: (t.erf(), t.gelu_erf()))(x)
    np.testing.assert_allclose(
        erf.cpu().numpy(), [math.erf(v) for v in data], rtol=1e-12
    )
    np.testing.assert_allclose(
        gelu.cpu().numpy(),
        [v * 0.5 * math.erfc(-v / math.sqrt(2)) for v in data],
        rtol=1e-12,
    )


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
def test_async_buffer_donation(platform):
    client = rv.XlaClient.cpu() if platform == "cpu" else cuda_client()
    host = rv.Tensor([1.0, 2.0, 3.0, 4.0], dtype="float32")
    step = client.jit(lambda x, y: x + y)
    x, y = client.put(host), client.put(host)
    for i in range(16):
        old = x
        x = step.run_buffers(old, y, donate_argnums=(0,))
        assert old.is_donated()
        assert not y.is_donated()
        if i == 0:
            misses = client.cache_info().misses
            with pytest.raises(RuntimeError, match="donated"):
                old.to_bytes()
            with pytest.raises(RuntimeError, match="donated"):
                step.run_buffers(old, y)
    assert client.cache_info().misses == misses
    assert step.cache_info().misses == 1
    assert isinstance(x.is_ready(), bool)
    view = x.to_device_tensor().reshape((2, 2)).t()
    assert view.block_until_ready() is view
    assert view.is_ready()
    assert x.block_until_ready() is x
    assert x.is_ready()
    np.testing.assert_array_equal(x.to_tensor().numpy(), host.numpy() * 17)
    z = step.run_buffers([x, y])
    client.synchronize()
    assert z.is_ready()
    np.testing.assert_array_equal(z.to_tensor().numpy(), host.numpy() * 18)
    np.testing.assert_array_equal(y.to_tensor().numpy(), host.numpy())


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
def test_donation_validation_and_multiple_outputs(platform):
    client = rv.XlaClient.cpu() if platform == "cpu" else cuda_client()
    host = rv.Tensor([1.0, 2.0, 3.0], dtype="float32")
    exe = client.compile(rv.make_ir(lambda a, b: (a.sum(), a + b, a - b), [host, host]))
    x, y = client.put(host), client.put(host)
    for indices in ((0, 0), (0, 2)):
        with pytest.raises(ValueError):
            exe.run_buffers(x, y, donate_argnums=indices)
    with pytest.raises(ValueError, match="duplicate"):
        exe.run_buffers(x, x, donate_argnums=[0])
    alias = y.to_device_tensor()
    with pytest.raises(ValueError, match="shared"):
        exe.run_buffers(x, y, donate_argnums=[0, 1])
    assert not x.is_donated() and not y.is_donated()
    np.testing.assert_array_equal(alias.cpu().numpy(), host.numpy())
    del alias
    with pytest.raises(ValueError, match="no matching output"):
        client.jit(lambda a: a.sum()).run_buffers(x, donate_argnums=[0])

    def bad_trace(a):
        raise LookupError("test tracing failure")

    with pytest.raises(LookupError, match="test tracing failure"):
        client.jit(bad_trace).run_buffers(x, donate_argnums=[0])
    assert not x.is_donated()
    total, add, sub = exe.run_buffers(x, y, donate_argnums=[1, 0])
    assert x.is_donated() and y.is_donated()
    assert total.to_tensor().item() == 6
    np.testing.assert_array_equal(add.to_tensor().numpy(), host.numpy() * 2)
    np.testing.assert_array_equal(sub.to_tensor().numpy(), np.zeros(3))


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_xla_triangular_solve(platform, dtype):
    client = rv.XlaClient.cpu() if platform == "cpu" else cuda_client()
    matrix = np.array([[2, 1, -2], [4, 3, 1], [1, -1, 4]], dtype=dtype)
    rhs = np.arange(1, 7, dtype=dtype).reshape(3, 2)

    def check(a, b, **options):
        def solve(x, y):
            return rv.linalg.triangular_solve(x, y, **options)

        host = [rv.Tensor.from_numpy(np.ascontiguousarray(t)) for t in (a, b)]
        expected = solve(*host).numpy()
        xs = [x.to_device(client.device) for x in host]
        for result in (solve(*xs), client.jit(solve)(*xs)):
            assert result.device == client.device
            np.testing.assert_allclose(
                result.cpu().numpy(), expected, rtol=1e-5, atol=1e-6
            )
        np.testing.assert_array_equal(xs[1].cpu().numpy(), b)

    check(matrix, rhs)
    check(matrix, rhs, upper=True, transpose=True, unit_diagonal=True)
    check(matrix, rhs.T, side="right", transpose=True)
    check(matrix, rhs[:, 0], upper=True)
    batch = np.stack([matrix, 2 * matrix])
    check(batch, rhs)
    check(batch, rhs.T, vector=True, upper=True, unit_diagonal=True)
    check(matrix, np.empty((3, 0), dtype=dtype))


def test_cpu_triangular_diagonal():
    a = rv.Tensor([[0.0, 0.0], [2.0, 0.0]], device="cpu")
    b = rv.Tensor([1.0, 4.0], device="cpu")
    np.testing.assert_array_equal(
        rv.linalg.triangular_solve(a, b, unit_diagonal=True).cpu().numpy(), [1.0, 2.0]
    )
    with pytest.raises((RuntimeError, ValueError), match="zero diagonal"):
        rv.linalg.triangular_solve(a, b).block_until_ready()


def test_cpu_ffi_native_capsule():
    client = rv.XlaClient.cpu()
    with pytest.raises(TypeError):
        client.register_cpu_handler("invalid", object())

    lapack = pytest.importorskip("jaxlib.cpu._lapack")
    lapack.initialize()
    handler = lapack.registrations().get("lapack_strsm_ffi")
    if handler is None:
        pytest.skip("jaxlib has no typed STRSM handler")
    client.register_cpu_handler("rivet_test_strsm", handler)
    # JAX's handler takes column-major operands and ASCII BLAS flags.
    solve = client.compile_stablehlo("""
      module {
        func.func @main(%a: tensor<2x2xf32>, %b: tensor<2x1xf32>) -> tensor<2x1xf32> {
          %x = stablehlo.custom_call @rivet_test_strsm(%a, %b) {
            api_version = 4 : i32,
            backend_config = {diag = 78 : ui8, side = 76 : ui8,
                              trans_x = 78 : ui8, uplo = 76 : ui8},
            operand_layouts = [dense<[0, 1]> : tensor<2xindex>,
                               dense<[0, 1]> : tensor<2xindex>],
            result_layouts = [dense<[0, 1]> : tensor<2xindex>]
          } : (tensor<2x2xf32>, tensor<2x1xf32>) -> tensor<2x1xf32>
          return %x : tensor<2x1xf32>
        }
      }
    """)
    a = rv.Tensor([[2, 0], [3, 4]], dtype="float32")
    b = rv.Tensor([[8], [20]], dtype="float32")
    np.testing.assert_allclose(solve(a, b).numpy(), [[4], [2]])


@pytest.mark.parametrize("dtype,ty", [(np.float32, "f32"), (np.float64, "f64")])
@pytest.mark.parametrize("k", [0, 7])
def test_cuda_ffi_gemm(dtype, ty, k):
    client = cuda_client()
    exe = client.compile_stablehlo(f"""
      module {{
        func.func @main(%a: tensor<5x{k}x{ty}>, %b: tensor<{k}x3x{ty}>) -> tensor<5x3x{ty}> {{
          %x = stablehlo.custom_call @rivet_cuda_gemm_v1(%a, %b) {{
            api_version = 4 : i32, backend_config = {{}},
            operand_layouts = [dense<[1, 0]> : tensor<2xindex>,
                               dense<[1, 0]> : tensor<2xindex>],
            result_layouts = [dense<[1, 0]> : tensor<2xindex>]
          }} : (tensor<5x{k}x{ty}>, tensor<{k}x3x{ty}>) -> tensor<5x3x{ty}>
          return %x : tensor<5x3x{ty}>
        }}
      }}
    """)
    a = np.arange(5 * k, dtype=dtype).reshape(5, k)
    b = np.arange(3 * k, dtype=dtype).reshape(k, 3)
    result = exe(rv.Tensor.from_numpy(a), rv.Tensor.from_numpy(b))
    np.testing.assert_array_equal(result.numpy(), a @ b)


def test_cuda_concurrent_cholesky_solve():
    client = cuda_client()
    rng = np.random.default_rng(23)
    a = rng.normal(size=(37, 37))
    a = a @ a.T + np.eye(37)
    b = rng.normal(size=(37, 5))

    def solve(a, b):
        l = a.cholesky()
        y = rv.linalg.triangular_solve(l, b)
        return rv.linalg.triangular_solve(l, y, transpose=True)

    x, y = rv.Tensor.from_numpy(a), rv.Tensor.from_numpy(b)
    exe = client.compile(rv.make_ir(solve, [x, y]))
    expected = np.linalg.solve(a, b)
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(exe, x, y * scale) for scale in range(1, 9)]
        for scale, job in enumerate(jobs, 1):
            np.testing.assert_allclose(
                job.result().numpy(), scale * expected, atol=1e-10
            )


def test_cuda_ffi_native_capsule():
    client = cuda_client()
    solver = pytest.importorskip("jax_cuda13_plugin._solver")
    handler = solver.registrations().get("cusolver_potrf_ffi")
    if handler is None:
        pytest.skip("JAX CUDA plugin has no typed POTRF handler")
    client.register_cuda_handler("rivet_test_cuda_potrf", handler)
    exe = client.compile_stablehlo("""
      module {
        func.func @main(%a: tensor<2x2xf32>) -> (tensor<2x2xf32>, tensor<i32>) {
          %x:2 = stablehlo.custom_call @rivet_test_cuda_potrf(%a) {
            api_version = 4 : i32, backend_config = {lower = true},
            operand_layouts = [dense<[0, 1]> : tensor<2xindex>],
            output_operand_aliases = [#stablehlo.output_operand_alias<
              output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>],
            result_layouts = [dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>]
          } : (tensor<2x2xf32>) -> (tensor<2x2xf32>, tensor<i32>)
          return %x#0, %x#1 : tensor<2x2xf32>, tensor<i32>
        }
      }
    """)
    lower, info = exe(rv.Tensor([[4.0, 2.0], [2.0, 5.0]], dtype="float32"))
    assert info.item() == 0
    np.testing.assert_allclose(np.tril(lower.numpy()), [[2.0, 0.0], [1.0, 2.0]])


def test_cpu_pool_reuses_only_released_outputs():
    client = rv.XlaClient.cpu()
    original = client.cpu_pool_info()["capacity_bytes"]
    data = np.arange(128 * 128, dtype=np.float32).reshape(128, 128)
    x = rv.Tensor.from_numpy(data).to_device("cpu")
    try:
        client.set_cpu_pool_capacity(0)
        client.set_cpu_pool_capacity(data.nbytes)
        square = client.jit(lambda t: t.square())
        before = client.cpu_pool_info()
        a = square(x).block_until_ready()
        alias = a.to_pjrt_buffer()
        del a
        assert client.cpu_pool_info()["cached_bytes"] == 0
        b = square(x).block_until_ready()
        assert client.cpu_pool_info()["misses"] == before["misses"] + 2
        del b
        assert client.cpu_pool_info()["cached_bytes"] == data.nbytes
        c = x.tanh().block_until_ready()
        assert client.cpu_pool_info()["hits"] == before["hits"] + 1
        np.testing.assert_array_equal(alias.to_tensor().numpy(), data**2)
        np.testing.assert_allclose(c.cpu().numpy(), np.tanh(data), atol=1e-6)
        del alias, c
        assert client.cpu_pool_info()["cached_bytes"] == data.nbytes
        client.set_cpu_pool_capacity(0)
        assert client.cpu_pool_info()["cached_bytes"] == 0
    finally:
        client.set_cpu_pool_capacity(original)


def test_cpu_eager_view_offsets_reuse_physical_executable():
    data = np.arange(48, dtype=np.float32).reshape(6, 8)
    x = rv.Tensor.from_numpy(data).cpu()
    rv.XlaClient.clear_primitive_cache()
    for col in (0, 3, 5, 1):
        view = x.narrow(1, col, 3)
        expected = data[:, col : col + 3]
        np.testing.assert_array_equal(view.square().numpy(), expected**2)
        np.testing.assert_array_equal(view.astype("float64").numpy(), expected)
    info = rv.XlaClient.primitive_cache_info()
    assert (info.misses, info.hits) == (1, 3)


def test_cpu_view_offsets_reuse_physical_executable():
    client = rv.XlaClient.cpu()
    data = np.arange(64, dtype=np.float32).reshape(8, 8)
    x = rv.Tensor.from_numpy(data).cpu()

    @client.jit
    def step(a, b, c):
        return a + b + c

    exact = rv.Tensor.ones((2, 3))
    pending = []
    for start in (0, 1, 4, 6):
        dense = x.reshape((64,)).narrow(0, 6 * start, 6).reshape((2, 3))
        col = 6 - start if start else 0
        strided = x.narrow(0, start, 2).narrow(1, col, 3)
        expected = data.ravel()[6 * start : 6 * start + 6].reshape(2, 3)
        expected = expected + data[start : start + 2, col : col + 3] + 1
        pending.append((step(dense, exact, strided), expected))
    for result, expected in reversed(pending):
        np.testing.assert_array_equal(result.numpy(), expected)
    info = client.cache_info()
    assert (info.misses, info.hits) == (2, 3)


def test_cpu_jit_fuses_input_views_without_donating_storage():
    client = rv.XlaClient.cpu()
    data = np.arange(128 * 128, dtype=np.float32).reshape(128, 128)
    host = rv.Tensor.from_numpy(data)
    resident = host.to_device("cpu")
    step = client.jit(lambda a, b: (a + b, a.square(), b.mean(-1)))
    before = client.cpu_pool_info()["donations"]
    for a, b, expected in [
        (host, host, data),
        (resident.t(), resident, data.T),
        (resident, resident, data),
    ]:
        added, squared, mean = step(a, b)
        np.testing.assert_array_equal(added.cpu().numpy(), expected + data)
        np.testing.assert_array_equal(squared.cpu().numpy(), expected**2)
        np.testing.assert_allclose(mean.cpu().numpy(), data.mean(-1))
    # The transpose is part of the computation and needs no donated temporary.
    assert client.cpu_pool_info()["donations"] == before
    np.testing.assert_array_equal(host.numpy(), data)
    np.testing.assert_array_equal(resident.cpu().numpy(), data)


def test_cpu_pool_concurrent_chains_keep_independent_results():
    client = rv.XlaClient.cpu()
    step = client.jit(lambda x: (x.square(), x + x))

    def chain(i):
        data = np.full((128, 128), i, dtype=np.float32)
        x = rv.Tensor.from_numpy(data).to_device("cpu")
        y, z = step(x)
        saved = y.to_pjrt_buffer()
        del y
        for _ in range(12):
            a, b = step(z)
            # Release the inputs after submitting dependent operations.
            z = (a - z.square()) + (b - z)
            del a, b
        np.testing.assert_array_equal(saved.to_tensor().numpy(), data**2)
        np.testing.assert_array_equal(z.cpu().numpy(), data * 2)

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(chain, range(1, 9)))


def test_jit_fuses_compiled_stages_and_eager_ops():
    client = rv.XlaClient.cpu()
    data = np.array([-2, 3], dtype=np.float32)
    x = rv.Tensor.from_numpy(data).to_device("cpu")
    stage = client.compile(rv.make_ir(lambda t: [t.square(), t + t], x))
    finish = client.compile_frozen(rv.make_ir(lambda a, b: a + b, [x, x]).freeze())

    def chain(t):
        a, b = stage(t)
        return finish(a, b) + t, a

    fused = client.jit(chain)
    for fn, count in ((chain, 3), (fused, 1), (fused, 1)):
        before = client.thread_execute_count()
        y, sq = fn(x)
        assert client.thread_execute_count() - before == count
        np.testing.assert_array_equal(y.cpu().numpy(), data**2 + 3 * data)
        np.testing.assert_array_equal(sq.cpu().numpy(), data**2)

    buf = client.put(x)
    before = client.thread_execute_count()
    out, _ = fused.run_buffers(buf)
    assert client.thread_execute_count() - before == 1
    np.testing.assert_array_equal(out.to_tensor().numpy(), data**2 + 3 * data)


def test_raw_stablehlo_requires_concrete_operands():
    client = rv.XlaClient.cpu()
    x = rv.Tensor.ones((4,))
    raw = client.compile_stablehlo(rv.make_ir(lambda t: t.square(), x).stablehlo_ir())
    with pytest.raises((ValueError, RuntimeError), match="concrete tensor"):
        client.jit(lambda t: raw(t))(x)


def test_block_until_ready_returns_original_outputs():
    client = rv.XlaClient.cpu()
    host = rv.Tensor.from_numpy(np.arange(4096, dtype=np.float32).reshape(64, 64))
    x = host.to_device("cpu")
    step = client.jit(lambda t: (t.square(), t + t))
    outputs = step(x)
    view = outputs[0].t()
    group = [view, x.square(), host, outputs[1], view]
    before = client.thread_execute_count()
    for value in (group, outputs, [], (), [view], view, host):
        assert rv.block_until_ready(value) is value
    assert client.thread_execute_count() == before
    assert all(t.is_ready() for t in group)
    np.testing.assert_array_equal(view.cpu().numpy(), host.numpy().T ** 2)
    with pytest.raises(TypeError):
        rv.block_until_ready([x, None])


def test_default_cpu_submits_to_pjrt():
    client = rv.XlaClient.cpu()
    x = rv.Tensor([1.0, 2.0])
    before = client.thread_execute_count()
    y = (x + x) * x
    assert client.thread_execute_count() - before == 2
    assert y.device == "cpu"
    np.testing.assert_array_equal(y.numpy(), [2.0, 8.0])


def test_external_buffer_read_only_lifetime_and_donation():
    client = rv.XlaClient.cpu()
    data = bytes([7]) * 128
    base = np.frombuffer(data, dtype=np.uint8).ctypes.data
    offset = -base % 64
    with pytest.raises(ValueError, match="alignment"):
        client.import_external_buffer(data, [16], "uint8", offset=offset + 1)
    with pytest.raises(ValueError, match="bounds"):
        client.import_external_buffer(data, [129], "uint8")
    buf = client.import_external_buffer(data, [16], "uint8", offset=offset)
    del data
    step = client.jit(lambda x: x + x)
    with pytest.raises(ValueError, match="read-only"):
        step.run_buffers(buf, donate_argnums=(0,))
    assert not buf.is_donated()
    assert step.run_buffers(buf).to_bytes() == bytes([14]) * 16
    assert buf.to_bytes() == bytes([7]) * 16


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
def test_runtime_scalar_operands_reuse_typed_primitive(platform):
    client = rv.XlaClient.cpu() if platform == "cpu" else cuda_client()
    assert rv.Primitive("bitwise_xor_scalar").param_kind == "dynamic"
    reverse = rv.Tensor.op_info("rsub_scalar")
    assert reverse["param_rule"] == rv.Primitive("rsub_scalar").param_rule == "left"
    assert reverse["tensor_op"] == "broadcast_sub"
    assert rv.Primitive("bitwise_xor_scalar").tensor_op == "bitwise_xor"
    assert rv.Primitive("pad_constant").param_kind == "mixed"
    assert rv.Primitive("sum").param_kind == "static"
    x = rv.Tensor([0, 1], dtype="int64", device=client.device)
    rv.XlaClient.clear_primitive_cache()
    for seed in [0, -(2**63), 2**63 - 1, 42]:
        state = rv.Tensor(seed, dtype="int64", device=client.device)
        for value in [seed, state]:
            np.testing.assert_array_equal(
                x.bitwise_xor(value).cpu().numpy(), [seed, seed ^ 1]
            )
    info = rv.XlaClient.primitive_cache_info()
    assert (info.misses, info.hits) == (1, 7)


def test_jit_explicit_scalar_methods():
    @rv.jit
    def transform(x, a, b):
        y = x.affine(a, b)
        return (
            y.add_scalar(b).rsub_scalar(a),
            y.clamp(-a, a),
            y.leaky_relu(a),
            y.gt_scalar(b),
            y.hypot_scalar(b),
            x.affine(a, 1.0),
        )

    x = rv.Tensor([-2.0, 0.0, 3.0], dtype="float32")
    for a, b in [(0.5, 1.0), (2.0, 4.0)]:
        y = x.numpy() * a + b
        ref = (
            a - (y + b),
            np.clip(y, -a, a),
            np.where(y < 0, a * y, y),
            y > b,
            np.hypot(y, b),
            x.numpy() * a + 1.0,
        )
        for value, expected in zip(transform(x, a, b), ref, strict=True):
            np.testing.assert_allclose(value.numpy(), expected, rtol=1e-6)
    assert transform.cache_info().hits == 1
