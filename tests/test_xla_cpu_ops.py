"""Check CPU lowering, compiled execution and eager parity."""

import numpy as np
import pytest

import rivet as rv
from rivet import Tensor as T
from rivet import linalg as la

pytestmark = pytest.mark.skipif(not hasattr(rv, "XlaClient"), reason="requires XLA")
CPU = "cpu"


def compare(fn, *inputs):
    expected = fn(*inputs)
    outputs = rv.XlaClient.cpu().jit(fn)(*inputs)
    for actual, ref in zip(outputs, expected, strict=True):
        assert actual.device == CPU
        assert actual.dtype == ref.dtype
        np.testing.assert_allclose(actual.numpy(), ref.numpy(), rtol=1e-6, atol=1e-7)


def test_cpu_registry():
    types = {r["name"]: set(r["supported_dtypes"]) for r in T.op_registry(device=CPU)}
    for op in ("conv2d", "avg_pool2d", "tensordot", "layer_norm", "masked_mean"):
        assert {"bfloat16", "float16", "float32", "float64"} <= types[op]
    assert {"float32", "float64"} <= types["fft"]
    assert {"int64", "float64"} <= types["is_close"]


@pytest.mark.parametrize("dtype", ["bfloat16", "float16", "float32", "float64"])
def test_standard_spatial_graph(dtype):
    x = T.from_numpy(np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4))
    x = x.astype(dtype)
    w = T.ones((1, 1, 2, 2), dtype=dtype)
    graph = rv.make_ir(lambda a, b: a.conv2d(b).avg_pool2d(2), [x, w])
    module = graph.stablehlo_ir(target="cpu")
    assert "stablehlo.convolution" in module
    assert "stablehlo.reduce_window" in module
    assert "custom_call" not in module
    result = rv.XlaClient.cpu().compile_stablehlo(module)(x, w)
    np.testing.assert_array_equal(result.astype("float32").numpy(), [[[[20.0]]]])


def test_masked_and_nan_reductions():
    x = T([[1.0, np.nan, 3.0], [5.0, 7.0, 9.0]])
    mask = T([[1], [0]], dtype="uint8")
    graph = rv.make_ir(lambda a, m: (a.nan_mean(1), a.masked_mean(m, 1)), [x, mask])
    module = graph.stablehlo_ir(target="cpu")
    assert "stablehlo.reduce" in module
    assert "custom_call" not in module
    means, masked = rv.XlaClient.cpu().compile_stablehlo(module)(x, mask)
    np.testing.assert_array_equal(means.numpy(), [2.0, 7.0])
    np.testing.assert_array_equal(masked.numpy(), [np.nan, 0.0])


def test_is_close_at_float_extremes():
    huge = np.finfo(np.float64).max
    x = T([huge, np.inf, -np.inf, np.nan], dtype="float64")
    y = T([-huge, np.inf, np.inf, np.nan], dtype="float64")
    graph = rv.make_ir(
        lambda a, b: a.is_close(b, rtol=1.5, atol=0.0, equal_nan=True), [x, y]
    )
    module = graph.stablehlo_ir(target="cpu")
    assert "custom_call" not in module
    result = rv.XlaClient.cpu().compile_stablehlo(module)(x, y)
    np.testing.assert_array_equal(result.numpy(), [0, 1, 0, 1])


def test_integer_runtime_checks():
    x = T([1, 2], dtype="int32", device=CPU)
    with pytest.raises(ValueError, match="expected U8"):
        x.where_cond(x, x)
    divide = rv.XlaClient.cpu().jit(lambda a, b: a.div(b))
    for fn, error in ((T.div, ZeroDivisionError), (divide, RuntimeError)):
        with pytest.raises(error, match="division by zero"):
            fn(x, x.zeros_like()).cpu()
        np.testing.assert_array_equal(fn(x, x).cpu().numpy(), [1, 1])


@pytest.mark.parametrize("dtype", ["uint8", "uint32", "int16", "int32", "int64"])
def test_integer_computation(dtype):
    x = T([[0, 2, 5], [1, 4, 7]], dtype=dtype)
    if dtype.startswith("int"):
        x = x - 3
    y = T([[1, 2, 2], [2, 1, 2]], dtype=dtype)
    compare(
        lambda a, b: (
            a.neg(),
            a.abs(),
            a.sign(),
            a.relu(),
            a.floor(),
            a.ceil(),
            a.round(),
            a.trunc(),
            a.affine(1.5, 2.0),
            a.powi(b),
            a.div(b),
            a.div_scalar(2),
            a / b[0],
            a.floor_divide(b),
            a.floor_divide_scalar(2),
            a.remainder(b),
            a.remainder_scalar(2),
            a.fmod(b),
            a.fmod_scalar(2),
            a.mean(),
            a.mean(1, keepdim=True),
            a.var(1),
            a.std(0, correction=0),
            *a.var_mean([0, 1], keepdim=True, correction=0),
            *a.std_mean(-1),
            a.to_mask().where_cond(a, b),
        ),
        x,
        y,
    )


@pytest.mark.parametrize(
    "fn",
    [
        lambda x: (
            x.roll_dims([-1, 2], [0, -1]),
            x.repeat_dim(1, 2),
            x.repeat_interleave(2, 1),
            x.repeat((1, 2)),
            x.roll(1, 0),
            x.unfold(1, 2, 1),
            x.diagonal(),
            x.diag(),
            x.trace(),
        ),
        lambda x: (
            x.movedims([0, 1], [-1, 0]),
            x.movedim(-1, 0),
            x.swap_dims(0, 1),
            x.unsqueeze_dims([0, 2]).squeeze_dims([2, 0]),
            x.unsqueeze(1).squeeze(),
            x.get_on_dim(1, 1),
            x[0],
            x[:, ::-1],
        ),
        lambda x: (
            *x.split(1),
            *x.chunk(2, 1),
            *x.split_with_sizes([1, 0, 2], 1),
            T.stack([x, x], 1),
            T.cat([x, x], 1),
            x.flip([1]),
        ),
        lambda x: (
            *T.meshgrid([x[0], x[1]], indexing="xy"),
            T.cartesian_grid([x[0], x[1]]),
            *T.copy_many_to([x, x], CPU),
            x.to_device(CPU),
            x.copy_to(CPU),
        ),
        lambda x: (
            x.rdiv_scalar(2.0),
            x.rsub_scalar(1.0),
            x.powi_scalar(3),
            x.clamp(1.0, 2.0),
            x.clamp_min(0.6),
            x.clamp_max(1.5),
            x.round_to(1),
        ),
        lambda x: (
            x.tensordot(x, axes=([1], [1])),
            x.tensordot(x.t(), 1),
            T.einsum("ij,kj->ik", [x, x]),
            x.layer_norm(3, bias=x[1]),
            x.rms_norm(3),
        ),
        lambda x: (
            x.cross(x),
            x.vector_norm(),
            x.normalize(),
            x.cosine_similarity(x),
            x.cov(),
            x.std(1, correction=0),
            x.var(1, correction=0),
        ),
        lambda x: (
            x.is_nan(),
            x.is_inf(),
            x.is_finite(),
            x.is_close(x),
            x.nan_to_num(),
            x.to_mask(),
            x.mask_fill(x.to_mask(), 2.0),
            x.masked_sum(x.to_mask()),
            x.masked_mean(x.to_mask(), 1),
        ),
        lambda x: (
            (m := x.to_mask()).logical_not(),
            m.logical_and(m),
            m.logical_or(m),
            m.logical_xor(m),
            m.any(),
            m.all(),
            m.any(1),
            m.all(1),
        ),
        lambda x: (
            x.argsort(),
            x.argsort_last_dim(True),
            x.sort(),
            *x.sort_with_indices(),
            x.topk(2),
            *x.topk_with_indices(2),
            x.argtopk(2),
        ),
        lambda x: (
            *x.min_with_indices(),
            *x.max_with_indices(),
            x.median(),
            *x.median_with_indices(),
            x.quantile(0.3),
            x.percentile(25.0),
            x.nan_min(),
            x.nan_max(),
            x.nan_sum(),
            x.nan_mean(),
        ),
        lambda x: (
            x.pad([(1, 2)]),
            x.pad_constant([(1, 2)], -3.0),
            x.pad_with_same(1, 1, 2),
            T.stack_padded([x, x], (3, 4), 0.0),
            T.pad_sequence([x, x]),
        ),
        lambda x: (
            x.fft(),
            x.rfft(),
            x.fft().ifft(),
            x.fft().fft_complex(),
            x.rfft().irfft(n=3),
            x.stft(2, 1),
        ),
        lambda x: (
            x.quantize(0.5, 3),
            x.quantize(0.5, 3).dequantize(0.5, 3),
            *x.quantize_dynamic(0),
        ),
        lambda x: (
            x.slice_assign((slice(None), 0), x[:, 1]),
            x.slice_fill((0, 1), 3.0),
            x.slice_scatter(x[:, 1:2], 1, 0),
            x.unfold(1, 2, 1).fold(1, 3, 1),
        ),
        lambda x: (*x.histogram(4, weights=x),),
    ],
)
def test_cpu_tensor_ops(fn):
    compare(fn, T([[1.2, 0.9, 2.5], [1.7, 0.35, 0.83]], dtype="float64"))


def test_cpu_index():
    def f(x, i, j):
        return (
            x.take(i),
            x.index_select(i, 0),
            x.embedding(i),
            x[i],
            x.gather(j, 0),
            x.scatter(j, x, 0),
            x.scatter_add(j, x, 0),
            x.index_add(i, x, 0),
            x.select_assign(i, x),
            x.gather_nd(i.unsqueeze(1)),
            x.scatter_nd(i.unsqueeze(1), x),
            i.one_hot(2),
            i.one_hot_fill(2, 3.0, -2.0),
            i.lengths_to_mask(3),
            i.bincount(2, max_bins=2),
        )

    compare(
        f,
        T([[2.0, 1.0], [3.0, 4.0]]),
        T([1, 0], dtype="int64"),
        T([[1, 0], [0, 1]], dtype="int64"),
    )


def test_cpu_linalg():
    def f(x, v, b, w):
        return (
            la.norm_l1(v),
            la.outer(v, v),
            la.addmm(x, x, x),
            la.addmv(v, x, v),
            la.addr(x, v, v),
            la.gram(x),
            la.gram_update(x, x),
            la.symmetric_rank1_update(x, v),
            la.symmetric_rank2_update(x, v, v),
            la.symmetric_rank2k_update(x, x, x),
            la.symmetric_matmul(x, x, side="right"),
            la.symmetric_mv(x, v),
            la.triangular_mv(x, v),
            la.triangular_matmul(x, x, transpose=True),
            la.matrix_copy(x, transpose=True),
            la.batch_mv(b, w),
            la.batch_addmv(w, b, w),
            la.batched_addmm(b, b, b),
            la.batched_addmm(x, b, b, reduce=True),
            x.solve(v),
            x.inv(),
            x.det(),
        )

    x = T([[4.0, 1.0], [1.0, 3.0]])
    compare(f, x, x[0], x.unsqueeze(0), x[0].unsqueeze(0))


def test_cpu_spatial():
    def f(x, k, g):
        a = x[:, :, 0, :]
        w = k[:, :, 0, :]
        return (
            x.max_pool2d(2),
            x.adaptive_max_pool2d((2, 2)),
            x.avg_pool2d(2),
            x.adaptive_avg_pool2d((2, 2)),
            a.interpolate1d(5),
            x.interpolate2d((3, 5)),
            a.upsample_nearest1d(6),
            x.upsample_nearest2d((4, 5)),
            x.upsample_bilinear2d((5, 5)),
            x.grid_sample_2d(g),
            x.conv2d(k),
            x.conv_transpose2d(k),
            a.conv1d(w),
            a.conv_transpose1d(w),
            x.reshape((1, 4, 4)).fold2d((3, 3), (2, 2)),
        )

    compare(
        f,
        T.from_numpy(np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4)),
        T.ones((1, 1, 2, 2)),
        T.zeros((1, 2, 2, 2)),
    )


def dynamic_results(t):
    return (
        t.argwhere(),
        *t.nonzero(),
        t.mask_select(t.to_mask()),
        *t.unique_with_counts(),
        t.repeat_interleave(t, 0),
        t.bincount(2),
        t.lengths_to_mask(),
    )


def test_cpu_dynamic_eager():
    for values in ([0, 2, 2], [1, 0, 0]):
        t = T(values, dtype="int64")
        for y, ref in zip(
            dynamic_results(t.to_device(CPU)), dynamic_results(t), strict=True
        ):
            assert y.device == CPU
            np.testing.assert_array_equal(y.cpu().numpy(), ref.cpu().numpy())
    compare(dynamic_results, T.zeros((0,), dtype="int64"))


def test_cpu_value_specialization():
    device = CPU
    client = rv.XlaClient.cpu()

    run = client.jit(dynamic_results)
    for values in ([0, 2, 2], [1, 0, 0], [0, 2, 2]):
        t = T(values, dtype="int64")
        for y, ref in zip(run(t.to_device(device)), dynamic_results(t), strict=True):
            assert y.device == device
            np.testing.assert_array_equal(y.cpu().numpy(), ref.numpy())
    assert client.cache_info().hits >= 1


@pytest.mark.parametrize(
    "factory",
    [
        lambda d: T.eye(3, device=d),
        lambda d: T.linspace(0.0, 2.0, 5, device=d),
        lambda d: T.logspace(0.0, 2.0, 5, device=d),
        lambda d: T.tril_mask((3, 2), device=d),
        lambda d: T.triu_mask((2, 3), device=d),
        lambda d: T.rand((2, 3), device=d, seed=4),
        lambda d: T.randn((2, 3), device=d, seed=4),
        lambda d: T.randperm(5, device=d, seed=4),
        lambda d: T.randint(1, 4, (3,), device=d, seed=4),
        lambda d: T.ones((3,), device=d).rand_like(seed=4),
        lambda d: T.ones((3,), device=d).randn_like(seed=4),
        lambda d: T.ones((3,), device=d).multinomial(2, seed=4),
        lambda d: T.ones((3,), device=d).categorical(seed=4),
    ],
)
def test_cpu_factory(factory):
    out = factory(CPU)
    assert out.device == CPU
    np.testing.assert_array_equal(out.cpu().numpy(), factory("cpu").numpy())


def test_cpu_host_scalars():
    x = T([2.0, -5.0, 1.0], device=CPU)
    assert not x.contains_nan()
    assert x.all_close(x)
    assert la.argmax_abs(x) == 1


@pytest.mark.parametrize(
    "method,target,args",
    [
        ("scale", "x", ""),
        ("axpy", "x", "x"),
        ("axpby", "x", "x"),
        ("copy_from", "x", "x"),
        ("addmm", "x", "xx"),
        ("addmv", "v", "xv"),
        ("addr", "x", "vv"),
        ("gram", "x", "x"),
        ("gram_update", "x", "x"),
        ("symmetric_rank1_update", "x", "v"),
        ("symmetric_rank2_update", "x", "vv"),
        ("symmetric_rank2k_update", "x", "xx"),
        ("baddbmm", "b", "bb"),
        ("addbmm", "x", "bb"),
        ("batch_addmv", "w", "bw"),
        ("batch_triangular_solve", "b", "b"),
        ("batch_triangular_solve_vector", "w", "b"),
    ],
)
def test_cpu_updates(method, target, args):
    def apply(device):
        x = T([[4.0, 1.0], [1.0, 3.0]], device=device)
        inputs = {"x": x, "v": x[0], "b": x.unsqueeze(0), "w": x[0].unsqueeze(0)}
        dest = rv.ExclusiveTensor(inputs[target])
        getattr(dest, method)(*(inputs[key] for key in args))
        np.testing.assert_array_equal(x.cpu().numpy(), [[4.0, 1.0], [1.0, 3.0]])
        result = dest.into_tensor()
        assert result.device == device
        return result.cpu().numpy()

    np.testing.assert_allclose(apply(CPU), apply("cpu"))


def test_cpu_pair_updates():
    x = rv.ExclusiveTensor(T([2.0, 3.0], device=CPU))
    y = rv.ExclusiveTensor(T([4.0, 5.0], device=CPU))
    x.swap(y)
    x.rotate(y, 0.0, 1.0)
    np.testing.assert_array_equal(x.into_tensor().cpu().numpy(), [2.0, 3.0])
    np.testing.assert_array_equal(y.into_tensor().cpu().numpy(), [-4.0, -5.0])


def test_cpu_dynamic_buffers_and_computed_mask():
    run = rv.XlaClient.cpu().jit(lambda t: t.mask_select(t.gt_scalar(1)))
    for values in ([2, 3, 1], [0, 0, 0], [1, 5, 0]):
        x = T(values, dtype="int32", device=CPU)
        output = run.run_buffers(x.to_pjrt_buffer())
        np.testing.assert_array_equal(
            output.to_tensor().numpy(), [n for n in values if n > 1]
        )


def test_cpu_nonfinite_and_empty_masks():
    compare(
        lambda x: (x.is_nan(), x.is_inf(), x.is_finite(), x.to_mask()),
        T([0.0, float("inf"), float("-inf"), float("nan")]),
    )
    compare(
        lambda x: (x.any(), x.all(), x.any(1), x.all(1)), T.zeros((2, 0), dtype="uint8")
    )
    compare(
        lambda x: (x.logical_not(), x.logical_xor(x.flip([0])), x.all()),
        T([0, 2, 255], dtype="uint8"),
    )


def test_cpu_kernel_parameter_identity():
    lo = (1 << 54) + 1
    x = T([0, lo + 5, (1 << 63) - 1], dtype="int64", device=CPU)
    fn = rv.jit(lambda x: x.clamp(lo, lo + 7).topk(2))
    np.testing.assert_array_equal(fn(x).cpu().numpy(), [lo + 7, lo + 5])
    for value in (lo, lo + 1, lo):
        np.testing.assert_array_equal(
            x.pad_constant([(1, 0)], value).cpu().numpy()[0], value
        )
    compare(lambda x: (x.rdiv_scalar(6),), T([2, 3], dtype="int32"))


def test_cpu_invalid_kernel_attributes():
    client = rv.XlaClient.cpu()
    x = T([1.0, 3.0, 2.0])
    text = rv.make_ir(lambda x: x.topk(2), x).stablehlo_ir(target="cpu")
    bad = text.replace("TopK_", "Unknown_")
    assert bad != text
    with pytest.raises(
        (ValueError, RuntimeError), match="unknown host kernel parameters"
    ):
        client.compile_stablehlo(bad)(x).numpy()


def test_explicit_rng_matches_generator_and_reuses_compilation():
    def draws(state, weights):
        u, state = state.rng_rand((2, 3))
        z, state = state.rng_randn((3,), dtype="float64")
        i, state = state.rng_randint(-(2**63), 2**63, (5,))
        p, state = state.rng_randperm(7)
        m, state = state.rng_multinomial(weights, 2)
        c, state = state.rng_categorical(weights)
        return u, z, i, p, m, c, state

    weights = T([[0.0, 2.0, 1.0], [1.0, 2.0, 3.0]])
    run = rv.XlaClient.cpu().jit(draws)
    for seed in (2**64 - 1, 0, 2**64 - 1):
        g = rv.Generator(seed)
        expected = (
            T.rand((2, 3), generator=g),
            T.randn((3,), dtype="float64", generator=g),
            T.randint(-(2**63), 2**63, (5,), generator=g),
            T.randperm(7, generator=g),
            weights.multinomial(2, generator=g),
            weights.categorical(generator=g),
            T.rng_state(g.state),
        )
        inputs = T.rng_state(seed, device=CPU), weights.to_device(CPU)
        for outputs in (draws(*inputs), run(*inputs)):
            for y, ref in zip(outputs, expected, strict=True):
                assert y.device == CPU and y.dtype == ref.dtype
                np.testing.assert_array_equal(y.cpu().numpy(), ref.numpy())
    assert run.cache_info().misses == 1


def test_rng_drives_dynamic_outputs():
    def sample(state, x):
        mask, next_state = state.rng_randint(0, 2, (1, 8), dtype="uint8")
        selected = x.mask_select(mask)
        return selected, selected.argwhere(), *selected.unique_with_counts(), next_state

    run = rv.XlaClient.cpu().jit(sample)
    x = T([[0, -1, 2, 3, -1, 2, 4, 0]] * 2, dtype="int32")
    sizes = set()
    for seed in (42, 1, 2, 42):
        expected = sample(T.rng_state(seed), x)
        actual = run(T.rng_state(seed, device=CPU), x.to_device(CPU))
        sizes.add(actual[0].shape)
        for y, ref in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(y.cpu().numpy(), ref.numpy())
    assert len(sizes) > 1


def test_dynamic_primitive_cache_uses_result_extent():
    rv.XlaClient.clear_primitive_cache()
    for values in ([0.0, -2.0, float("nan")], [0.0, 0.0, 0.0], [-1.0, 3.0, 0.0]):
        x = T(values, dtype="float32")
        actual = x.to_device(CPU).argwhere()
        np.testing.assert_array_equal(actual.cpu().numpy(), np.argwhere(values))
    info = rv.XlaClient.primitive_cache_info()
    assert (info.misses, info.hits) == (2, 1)


def test_rng_state_is_transactional():
    g = rv.Generator(42)
    with pytest.raises(ValueError, match="positive weights"):
        T([0.0, 0.0], device=CPU).multinomial(1, generator=g)
    assert g.state == 42
    assert T.rand((0,), device=CPU, generator=g).shape == (0,)
    assert g.state == 42
    actual = T.randn((5,), device=CPU, generator=g)
    ref = rv.Generator(42)
    np.testing.assert_array_equal(
        actual.cpu().numpy(), T.randn((5,), generator=ref).numpy()
    )
    assert g.state == ref.state


def test_host_buffer_downloads_only_logical_values():
    x = T([[1, 2, 3], [4, 5, 6]], dtype="int32", device=CPU)
    buffer = x[:, 1:].t().host_buffer()
    assert len(buffer) == 4 and buffer.nbytes == 16
    host = buffer.to_tensor((2, 2))
    assert host.device == "cpu"
    np.testing.assert_array_equal(host.numpy(), [[2, 5], [3, 6]])
    np.testing.assert_array_equal(host.to_device(CPU).cpu().numpy(), host.numpy())


def test_host_ffi_symbols_bind_the_operation_and_validate_results():
    x = T([1.0, 3.0, 2.0])
    handlers = T.host_ffi_registry()
    module = rv.make_ir(lambda t: t.topk(2), x).stablehlo_ir(target="cpu")
    assert handlers["topk"] in module
    assert "topk:" not in module
    client = rv.XlaClient.cpu()
    # ArgTopK takes identical options but returns an integer index tensor.
    bad = module.replace(handlers["topk"], handlers["argtopk"])
    with pytest.raises((ValueError, RuntimeError), match="host result dtype mismatch"):
        client.compile_stablehlo(bad)(x).numpy()
    np.testing.assert_array_equal(client.compile_stablehlo(module)(x).numpy(), [3, 2])
