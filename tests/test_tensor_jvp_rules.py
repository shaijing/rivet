import numpy as np
import pytest

import rivet as rv
from rivet import Tensor


def leaves(y):
    return (y,) if isinstance(y, Tensor) else tuple(y)


# Centered finite differences through order four, derived by requiring
# exactness on monomials of degree 0..10. Sample only primal computations.
_NODES = np.arange(-5.0, 6.0)
_WEIGHTS = np.linalg.solve(
    np.vander(_NODES, increasing=True).T, np.eye(11)[:, 1:5] * [1.0, 2.0, 6.0, 24.0]
).T


def check_taylor_orders(f, xs, direction, evaluate):
    # Curved inputs also exercise higher coefficients of linear primitives.
    seeds = tuple([v, v * 0.6, v * (-1.2), v * 2.4] for v in direction)
    y, terms = rv.jet(f, xs, seeds)
    series = (terms,) if isinstance(y, Tensor) else terms
    step = 0.004
    samples = [
        evaluate(t + 0.3 * t**2 - 0.2 * t**3 + 0.1 * t**4) for t in _NODES * step
    ]
    for j, (out, ds) in enumerate(zip(leaves(y), series, strict=True)):
        if not out.dtype.startswith("float"):
            for d in ds:
                np.testing.assert_array_equal(d.numpy(), 0)
            continue
        samples_j = np.stack([ys[j].numpy() for ys in samples])
        diff = samples_j - samples_j[5]
        for k, (d, w) in enumerate(zip(ds, _WEIGHTS, strict=True), 1):
            expected = np.tensordot(w, diff, axes=1) / step**k
            np.testing.assert_allclose(
                d.numpy(),
                expected,
                rtol=1e-5,
                atol=[1e-8, 1e-7, 4e-6, 4e-4][k - 1],
                err_msg=f"Taylor order {k}",
            )


def check_rule(f, *arrays, check_series=True):
    rng = np.random.default_rng(774)
    xs = tuple(Tensor.from_numpy(x) for x in arrays)
    ds = tuple(rng.normal(size=x.shape) for x in arrays)
    direction = tuple(map(Tensor.from_numpy, ds))

    def evaluate(h):
        return leaves(
            f(*(Tensor.from_numpy(x + h * d) for x, d in zip(arrays, ds, strict=True)))
        )

    if check_series:
        check_taylor_orders(f, xs, direction, evaluate)
    y, direct = rv.jvp(f, xs, direction)
    _, push = rv.linearize(f, xs)
    h = 1e-5
    seeds = []
    dot = 0.0
    for out, actual, dy, plus, minus in zip(
        leaves(y),
        leaves(direct),
        leaves(push(direction)),
        evaluate(h),
        evaluate(-h),
        strict=True,
    ):
        np.testing.assert_allclose(actual.numpy(), dy.numpy(), rtol=1e-9, atol=1e-10)
        if not out.dtype.startswith("float"):
            np.testing.assert_array_equal(dy.numpy(), 0)
            seeds.append(out.zeros_like())
            continue
        expected = (plus.numpy() - minus.numpy()) / (2 * h)
        np.testing.assert_allclose(dy.numpy(), expected, rtol=2e-5, atol=1e-7)
        seed = rng.normal(size=out.shape)
        dot += np.vdot(expected, seed)
        seeds.append(Tensor.from_numpy(seed))
    cotangent = seeds[0] if isinstance(y, Tensor) else type(y)(seeds)
    gradients = push.transpose()(cotangent)
    adjoint = sum(np.vdot(g.numpy(), d) for g, d in zip(gradients, ds, strict=True))
    np.testing.assert_allclose(dot, adjoint, rtol=2e-5, atol=1e-7)


@pytest.mark.parametrize(
    "method",
    [
        "min",
        "max",
        "prod",
        "std",
        "std_mean",
        "cumprod",
        "cummin",
        "cummax",
        "sort",
        "sort_with_indices",
        "median",
        "median_with_indices",
        "min_with_indices",
        "max_with_indices",
        "nan_min",
        "nan_max",
        "nan_mean",
        "nan_sum",
        "normalize",
        "vector_norm",
        "cov",
        "fft",
        "rfft",
    ],
)
def test_axis_rules(method):
    check_rule(
        lambda x: getattr(x, method)(1),
        np.array([[1.2, -0.9, 2.5], [-1.7, 0.35, 0.83]]),
    )


@pytest.mark.parametrize("method", ["cholesky", "lu", "qr", "svd", "eigh", "inv", "det"])
def test_factorization(method):
    check_rule(lambda x: getattr(x, method)(), np.array([[3.7, 0.2], [0.2, 1.8]]))


@pytest.mark.parametrize("shape", [(2, 3), (3, 2)])
@pytest.mark.parametrize("method", ["svd", "qr", "lu"])
def test_rectangular_factorization(method, shape):
    # The wider Taylor stencil crosses a sign change of the factor vectors
    # on the random fixture. Keep its local JVP/VJP check and use a stable
    # orientation for the fourth-order comparison.
    check_rule(
        lambda x: getattr(x, method)(),
        np.random.default_rng(7).normal(size=shape),
        check_series=False,
    )
    check_rule(
        lambda x: getattr(x, method)(),
        np.array([1.8, 0.5, -0.4, 2.3, 1.2, 0.7]).reshape(shape),
    )


@pytest.mark.parametrize(
    "f",
    [
        lambda x: x.topk_with_indices(2),
        lambda x: x.quantile(0.35),
        lambda x: x.percentile(75),
        lambda x: x.layer_norm(3),
        lambda x: x.rms_norm(3),
        lambda x: x.pad([(1, 2)], mode="reflect"),
        lambda x: x.quantize_dynamic(0),
        lambda x: x.stft(2, 1),
        lambda x: x.unfold(1, 2, 1),
        lambda x: x.roll(1, 1),
        lambda x: x.repeat_interleave(2, 1),
        lambda x: x.movedim(1, 0),
        lambda x: x[:, 1:],
        lambda x: x.histogram(4),
    ],
)
def test_misc_rules(f):
    check_rule(f, np.array([[1.2, -0.9, 2.5], [-1.7, 0.35, 0.83]]))


@pytest.mark.parametrize(
    "method",
    [
        "atan2",
        "hypot",
        "remainder",
        "fmod",
        "minimum",
        "maximum",
        "cross",
        "cosine_similarity",
    ],
)
def test_binary_rules(method):
    check_rule(
        lambda x, y: getattr(x, method)(y),
        np.array([0.3, -1.1, 2.5]),
        np.array([0.71, 0.9, -1.81]),
    )


def test_tensor_products_and_solve():
    a = np.array([[1.3, 0.5], [0.8, 2.5]])
    b = np.array([[1.2, 0.4], [0.1, 0.8]])
    check_rule(lambda x, y: x.solve(y), a, b)
    check_rule(lambda x, y: x.tensordot(y, 1), a, b)
    check_rule(lambda x, y: Tensor.einsum("ij,jk->ik", [x, y]), a, b)
    check_rule(lambda x, y: Tensor.meshgrid([x, y]), a[0], b[0])
    check_rule(lambda x, y: Tensor.stack_padded([x, y], [3], 0.5), a[0], b[0])


def test_product_with_zeros():
    x = Tensor([[2.0, 0.0, 3.0], [0.0, 4.0, 0.0]])
    g = rv.grad(lambda a: a.prod(1).sum(), x)
    np.testing.assert_array_equal(g.numpy(), [[0.0, 6.0, 0.0], [0.0, 0.0, 0.0]])


@pytest.mark.parametrize(
    "f",
    [
        lambda x: x.avg_pool2d(2, 1),
        lambda x: x.max_pool2d(2, 1),
        lambda x: x.adaptive_max_pool2d((2, 2)),
        lambda x: x.adaptive_avg_pool2d((2, 2)),
        lambda x: x.interpolate2d((2, 2), mode="bilinear"),
    ],
)
def test_pool(f):
    check_rule(f, np.arange(9.0).reshape(1, 3, 3))


@pytest.mark.parametrize("padding", ["zeros", "border", "reflection"])
def test_grid(padding):
    check_rule(
        lambda x, g: x.grid_sample_2d(g, padding_mode=padding),
        np.arange(9.0).reshape(1, 3, 3),
        np.array([[[0.25, 0.54], [-1.15, -0.3]]]),
    )


def test_conv():
    check_rule(
        lambda x, w, b: x.conv2d(w, b),
        np.arange(9.0).reshape(1, 3, 3),
        np.array([[[[1.0, 2.0], [3.0, 4.0]]]]),
        np.array([0.25]),
    )


def test_registry_has_static_rules():
    kinds = {
        row["name"]: rv.Primitive(row["name"]).jvp_kind for row in Tensor.op_registry()
    }
    assert set(kinds.values()) == {
        "independent",
        "zero",
        "linear",
        "bilinear",
        "composite",
        "custom",
        "non_differentiable",
    }
    assert kinds["matmul"] == "bilinear"
    assert kinds["argmax"] == "zero"
    assert kinds["rand"] == "independent"
    assert kinds["addmm_"] == "non_differentiable"


@pytest.mark.parametrize(
    "f",
    [
        lambda x, y: rv.linalg.triangular_solve(x, y, upper=True, unit_diagonal=True),
        lambda x, y: rv.linalg.triangular_solve(x, y, transpose=True, side="right"),
        lambda x, y: rv.linalg.triangular_matmul(
            x, y, transpose=True, side="right", unit_diagonal=True
        ),
        lambda x, y: rv.linalg.symmetric_matmul(x, y, side="right"),
        lambda x, y: rv.linalg.gram_update(x, y, transpose=True, alpha=0.5, beta=0.2),
        lambda x, y: rv.linalg.symmetric_rank2k_update(x, x, y, upper=True),
        lambda x, y: rv.linalg.addmm(x, x, y, alpha=0.2, beta=0.3),
        lambda x, y: rv.linalg.matrix_copy(x, transpose=True, alpha=2.5),
        lambda x, y: rv.linalg.symmetric_rank1_update(x, y.get_on_dim(0, 0)),
        lambda x, y: rv.linalg.symmetric_rank2_update(
            x, y.get_on_dim(0, 0), y.get_on_dim(0, 1)
        ),
        lambda x, y: rv.linalg.addmv(y.get_on_dim(0, 0), x, y.get_on_dim(0, 1)),
        lambda x, y: rv.linalg.triangular_mv(x, y.get_on_dim(0, 1)),
        lambda x, y: rv.linalg.addr(x, y.get_on_dim(0, 0), y.get_on_dim(0, 1)),
    ],
)
def test_structured_matrices(f):
    check_rule(
        f, np.array([[1.3, 0.5], [0.8, 2.5]]), np.array([[1.2, 0.4], [0.1, 0.8]])
    )


@pytest.mark.parametrize(
    "f",
    [
        lambda x, y: rv.linalg.batched_addmm(y, x, y),
        lambda x, y: rv.linalg.batched_addmm(x, y, x, reduce=True),
        lambda x, y: rv.linalg.batch_triangular_solve(
            x, y, transpose=True, side="right"
        ),
        lambda x, y: rv.linalg.batch_triangular_solve_vector(
            x, y.get_on_dim(1, 0), upper=True
        ),
        lambda x, y: rv.linalg.batch_addmv(y.get_on_dim(1, 0), x, y.get_on_dim(1, 1)),
    ],
)
def test_batch_matrices(f):
    check_rule(f, np.array([[1.3, 0.5], [0.8, 2.5]]), np.arange(8.0).reshape(2, 2, 2))


def test_selection_rules():
    x = np.array([[1.3, 0.5], [0.8, 2.5]])
    mask = Tensor([[1, 0], [0, 1]], dtype="uint8")
    i = Tensor([1, 1], dtype="int64")
    j = Tensor([[1, 0], [1, 1]], dtype="int64")
    check_rule(lambda a, b: mask.where_cond(a, b), x[0], x)
    check_rule(lambda a: a.index_select(i, 0), x)
    check_rule(lambda a: a.gather(j, 1), x)
    check_rule(lambda a: a.gather_nd(j), x)
    check_rule(lambda a: a.mask_select(mask), x)
    check_rule(lambda a: a.mask_fill(mask, 2.0), x)
    check_rule(lambda a: a.masked_mean(mask, 1), x)
    check_rule(lambda a: a.masked_sum(mask, 0), x)
    check_rule(lambda a: a.masked_softmax(mask, 1), x)
    check_rule(lambda a: a.embedding(i), x)
    check_rule(lambda a, b: a.scatter(j, b, 1), x, x + 1)
    check_rule(lambda a, b: a.scatter_add(j, b, 1), x, x + 1)
    check_rule(lambda a, b: a.index_add(i, b, 1), x, x + 1)
    check_rule(lambda a, b: a.select_assign(i, b, 1), x, x + 1)
    check_rule(
        lambda a, b: Tensor.pad_sequence(
            [a, b], 2.0, padding_side="left", return_lengths=True
        ),
        x[0],
        x[0, :1],
    )


def test_discrete_outputs():
    x = Tensor([0.3, 0.1, 0.8])
    (_, i), (_, di) = rv.jvp(lambda a: a.sort_with_indices(), x, x)
    assert di.dtype == i.dtype
    np.testing.assert_array_equal(di.numpy(), 0)
    with pytest.raises(ValueError, match="floating-point"):
        rv.grad(lambda a: a.argmax(0), x)
    _, dy = rv.jvp(lambda a: a.argmax(0), x, x)
    np.testing.assert_array_equal(dy.numpy(), 0)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
def test_quantile_promotes_the_direction_and_transposes_the_cast(dtype):
    x = Tensor([1.0, 3.0, 2.0], dtype=dtype)
    y, dy = rv.jvp(lambda a: a.quantile(0.25), x, x)
    assert y.dtype == dy.dtype == "float64"
    np.testing.assert_allclose(dy.numpy(), 1.5)
    g = rv.grad(lambda a: a.quantile(0.25), x)
    assert g.dtype == dtype
    np.testing.assert_allclose(g.astype("float64").numpy(), [0.5, 0.0, 0.5])


def test_calibration_and_weighted_counts():
    x = Tensor([1.0, 3.0, -2.0], dtype="float64")
    codes, scale, zero = x.quantize_dynamic()
    _, dy = rv.jvp(lambda s: codes.dequantize(s, zero, dtype="float64"), scale, scale)
    np.testing.assert_allclose(dy.numpy(), x.numpy(), atol=0.02)
    check_rule(
        lambda t, w: t.histogram(3, weights=w),
        np.array([1.1, 2.1, 0.8]),
        np.array([1.0, 2.0, 3.0]),
    )


@pytest.mark.parametrize(
    "method", ["conv1d", "conv_transpose1d", "conv2d", "conv_transpose2d"]
)
def test_convolution_bias_and_weight_directions(method):
    n = 1 if method.endswith("1d") else 2
    x = np.arange(3**n, dtype=float).reshape((1,) + (3,) * n)
    w = np.arange(2**n, dtype=float).reshape((1, 1) + (2,) * n)
    check_rule(lambda a, b, c: getattr(a, method)(b, c), x, w, np.array([0.3]))


def test_spectral_directions():
    x = np.array([1.2, 0.7, 0.1, -1.0])
    check_rule(lambda a, w: a.stft(4, 2, window=w), x, np.array([0.3, 1.0, 0.7, 0.4]))
    check_rule(lambda a: a.fft().ifft(), x)
    check_rule(lambda a: a.fft().fft_complex(), x)
    check_rule(lambda a: a.rfft().irfft(), x)


def test_index_and_update_directions():
    x = np.array([[0.1, 0.2], [0.5, 0.7]])
    i = Tensor([1, 0], dtype="int64")
    j = Tensor([[1], [0]], dtype="int64")
    check_rule(lambda a: a[i, 1], x)
    check_rule(lambda a: a.take(j, 0), x)
    check_rule(lambda a: a[::-1, 1:], x)
    check_rule(lambda a: a.slice_fill((0, slice(None)), 3.0), x)
    check_rule(lambda a, b: a.slice_assign((0, slice(None)), b), x, x[0])
    check_rule(lambda a, b: a.scatter_nd(j, b), x, x + 1)
    check_rule(lambda a, b: a.slice_scatter(b, 1, 0), x, x[:, :1])
    check_rule(lambda a: a.repeat_interleave(i, 1), x)
    check_rule(lambda a: a.pad_with_same(0, 1, 2), x)
    check_rule(lambda a: a.unfold(1, 2, 1).fold(1, 2, 1), x)


def test_affine_normalization_and_broadcast():
    x = np.array([[0.1, -0.2], [0.5, 0.7]])
    check_rule(lambda a, w, b: a.layer_norm(2, w, b), x, x[0], x[1])
    check_rule(lambda a, w: a.rms_norm(2, w), x, x[0])
    check_rule(lambda a, b: a.atan2(b), x, x[0])
    check_rule(lambda a, b: a.hypot(b), x, x[0])
    check_rule(lambda a: a.vector_norm(1, p=3.0), x)
    check_rule(lambda a: a.vector_norm(1, p=float("inf")), x)
    check_rule(lambda a: a.powi(Tensor([2, 3], dtype="int32")), x)


@pytest.mark.parametrize(
    "f",
    [
        lambda a, b: a.pow(b),
        lambda a, b: a / b,
        lambda a, b: a * b + a - b,
        lambda a, b: a.log_sum_exp((0, 1)) + b.mean(),
        lambda a, b: (a * b).log_softmax(1),
        lambda a, b: a.matmul(b).softmax(0),
        lambda a, b: a.var_mean(0, correction=0),
        lambda a, b: a.std_mean(1, correction=0),
        lambda a, b: a.norm() + b.norm(),
        lambda a, b: a.powf(2.5) + b.powi_scalar(4),
    ],
)
def test_composed_smooth_rules(f):
    a = np.array([[0.9, 1.4], [1.2, 2.1]])
    b = np.array([[1.2, 1.8], [2.4, 0.7]])
    check_rule(f, a, b)
