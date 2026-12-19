"""Compare CPU custom calls and StableHLO operations with typed native replay."""

import numpy as np
import pytest

import rivet as rv
from rivet import Tensor as T
from rivet import linalg as la

pytestmark = pytest.mark.skipif(not hasattr(rv, "XlaClient"), reason="requires XLA")
CPU = "xla:cpu"


def compare(fn, *inputs):
    expected = fn(*inputs)
    xs = [x.to_device(CPU) for x in inputs]
    for outputs in (fn(*xs), rv.XlaClient.cpu().jit(fn)(*xs)):
        for actual, ref in zip(outputs, expected, strict=True):
            assert actual.device == CPU
            assert actual.dtype == ref.dtype
            np.testing.assert_allclose(
                actual.cpu().numpy(), ref.cpu().numpy(), rtol=1e-6, atol=1e-7
            )


def test_cpu_registry():
    def capabilities(device):
        return {
            r["name"]: set(r["supported_dtypes"]) for r in T.op_registry(device=device)
        }

    assert capabilities(CPU) == capabilities("cpu")


def test_integer_runtime_checks():
    x = T([1, 2], dtype="int32", device=CPU)
    with pytest.raises(ValueError, match="expected U8"):
        x.where_cond(x, x)
    divide = rv.XlaClient.cpu().jit(lambda a, b: a.div(b))
    for fn in (T.div, divide):
        with pytest.raises(RuntimeError, match="division by zero"):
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


@pytest.mark.parametrize("device", ["cpu", CPU])
def test_cpu_value_specialization(device):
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
    bad = text.replace("topk:TopK", "topk:Unknown")
    assert bad != text
    with pytest.raises(
        (ValueError, RuntimeError), match="unknown CPU kernel parameters"
    ):
        client.compile_stablehlo(bad)(x).numpy()
