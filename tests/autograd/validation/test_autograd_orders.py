"""Exercise advertised orders with input-only, seed-only and joint histories."""

import re
from pathlib import Path

import numpy as np
import pytest
from test_autograd_gradcheck import SMOOTH
from test_autograd_spatial_orders import CASES as SPATIAL

from rivet import Tensor
from rivet.autograd import grad, vjp

IDX = Tensor([1, 0, 1], dtype="int64")
MASK = Tensor([1, 0, 1], dtype="uint8")
OPS = {
    **SMOOTH,
    "outer": lambda x: x[0].outer(x[1]),
    "cross": lambda x: x.cross(x.ones_like()),
    "cov": lambda x: x.cov(),
    "interpolate1d": lambda x: x.interpolate1d(5, mode="linear"),
    "interpolate2d": lambda x: x.unsqueeze(0).interpolate2d((3, 5), mode="bilinear"),
    "upsample_nearest1d": lambda x: x.upsample_nearest1d(5),
    "upsample_nearest2d": lambda x: x.unsqueeze(0).upsample_nearest2d((3, 5)),
    "upsample_bilinear2d": lambda x: x.unsqueeze(0).upsample_bilinear2d((3, 5)),
    "grid_sample_2d": lambda x: x.unsqueeze(0).grid_sample_2d(
        Tensor([[[0.2, 0.3]]], dtype=x.dtype)
    ),
    "fold": lambda x: x.fold(0, 6, 1),
    "fold2d": lambda x: x.fold2d((2, 4), (2, 2)),
    "scatter": lambda x: x.scatter(IDX.unsqueeze(0).broadcast_to(x.shape), x, 1),
    "scatter_add": lambda x: x.scatter_add(
        IDX.unsqueeze(0).broadcast_to(x.shape), x, 1
    ),
    "index_add": lambda x: x.index_add(IDX, x, 1),
    "gather_nd": lambda x: x.gather_nd(IDX.unsqueeze(1)),
    "scatter_nd": lambda x: x.scatter_nd(IDX.unsqueeze(1), x[:3]),
    "select_assign": lambda x: x.select_assign(IDX, x[:3]),
    "slice_assign": lambda x: x.slice_assign(slice(None, None, 2), x[:2]),
    "slice_fill": lambda x: x.slice_fill(slice(None, None, 2), 0.3),
    "slice_scatter": lambda x: x.slice_scatter(x[:2], 0, 1),
    "slice_scatter0": lambda x: x.slice_scatter0(x[:2], 1),
    "mask_select": lambda x: x.mask_select(MASK),
    "masked_sum": lambda x: x.masked_sum(MASK, 1),
    "masked_mean": lambda x: x.masked_mean(MASK, 1),
    "nan_to_num": Tensor.nan_to_num,
    "nan_min": Tensor.nan_min,
    "nan_max": Tensor.nan_max,
    "nan_sum": Tensor.nan_sum,
    "nan_mean": Tensor.nan_mean,
    "pad": lambda x: x.pad([(1, 2)], "circular"),
    "pad_constant": lambda x: x.pad_constant([(1, 2)], 0.4),
    "pad_with_same": lambda x: x.pad_with_same(1, 2, 1),
    "pad_with_zeros": lambda x: x.pad_with_zeros(0, 2, 3),
    "pad_sequence": lambda x: Tensor.pad_sequence([x[:2], x]),
    "stack_padded": lambda x: Tensor.stack_padded([x, x[:2]], (5, 4), 0.2),
    "min": lambda x: x.min(0),
    "max": lambda x: x.max(1),
    "min_with_indices": lambda x: x.min_with_indices(0)[0],
    "max_with_indices": lambda x: x.max_with_indices(1)[0],
    "minimum": lambda x: x.minimum(0.4),
    "maximum": lambda x: x.maximum(0.4),
    "clamp": lambda x: x.clamp(0.3, 0.6),
    "clamp_max": lambda x: x.clamp_max(0.6),
    "clamp_min": lambda x: x.clamp_min(0.3),
    "prod": lambda x: x.prod(1),
    "var": lambda x: x.var(1),
    "std": lambda x: x.std(1),
    "var_mean": lambda x: sum(x.var_mean(1), x[0, 0] * 0),
    "std_mean": lambda x: sum(x.std_mean(1), x[0, 0] * 0),
    "norm": Tensor.norm,
    "norm_l1": Tensor.norm_l1,
    "vector_norm": lambda x: x.vector_norm(1, p=2.5),
    "normalize": lambda x: x.normalize(1, p=2.5),
    "cosine_similarity": lambda x: x.cosine_similarity(x.ones_like(), 1),
    "cumprod": lambda x: x.cumprod(1),
    "cummax": lambda x: x.cummax(1)[0],
    "cummin": lambda x: x.cummin(1)[0],
    "sort": lambda x: x.sort(0),
    "sort_with_indices": lambda x: x.sort_with_indices(0)[0],
    "topk": lambda x: x.topk(2),
    "topk_with_indices": lambda x: x.topk_with_indices(2)[0],
    "median": lambda x: x.median(1),
    "median_with_indices": lambda x: x.median_with_indices(1)[0],
    "quantile": lambda x: x.quantile(0.36),
    "percentile": lambda x: x.percentile(36),
    **{
        name: lambda x, name=name: getattr(x, name)()
        for name in [
            "neg",
            "t",
            "flatten",
            "flatten_all",
            "contiguous",
            "force_contiguous",
            "exp",
            "log",
            "copy",
            "sum",
            "square",
            "mean",
            "relu",
            "diagonal",
            "trace",
            "tril",
            "triu",
        ]
    },
    **{
        name: lambda x, name=name: getattr(x, name)(1.25)
        for name in [
            "add_scalar",
            "sub_scalar",
            "mul_scalar",
            "div_scalar",
            "rsub_scalar",
            "rdiv_scalar",
        ]
    },
    "cat": lambda x: Tensor.cat([x, x]),
    "stack": lambda x: Tensor.stack([x, x]),
    "meshgrid": lambda x: Tensor.meshgrid([x[0], x[1]], indexing="xy")[1],
    "cartesian_grid": lambda x: Tensor.cartesian_grid([x[0], x[1]]),
    "broadcast_pow": lambda x: x.broadcast_pow(x[0]),
    "chunk": lambda x: x.chunk(2)[0],
    "repeat": lambda x: x.repeat((1, 2)),
    "narrow": lambda x: x.narrow(0, 1, 2),
    "get_on_dim": lambda x: x.get_on_dim(1, 0),
    "unfold": lambda x: x.unfold(1, 2, 1),
    "reshape": lambda x: x.reshape((2, 6)),
    "view": lambda x: x.view((4, 1, 3)),
    "transpose": lambda x: x.transpose(0, 1),
    "permute": lambda x: x.permute((1, 0)),
    "squeeze": lambda x: x.unsqueeze(1).squeeze(1),
    "unsqueeze": lambda x: x.unsqueeze(0),
    "copy_to": lambda x: x.copy_to("cpu"),
    "to_device": lambda x: x.to_device("cpu"),
    "matmul": lambda x: x.matmul(x.t()),
    "dot": lambda x: x[0].dot(x[1]),
    "mv": lambda x: x.mv(x[0]),
    "index_select": lambda x: x.index_select(IDX, 0),
    "mask_fill": lambda x: x.mask_fill(MASK, 0.2),
    "gather": lambda x: x.gather(IDX.unsqueeze(0), 1),
    "embedding": lambda x: x.embedding(IDX),
    "where_cond": lambda x: MASK.where_cond(x, -x),
    "split": lambda x: x.split(2)[1],
    "split_with_sizes": lambda x: x.split_with_sizes([1, 3])[1],
    "movedim": lambda x: x.movedim(0, 1),
    "movedims": lambda x: x.movedims([0], [1]),
    "swap_dims": lambda x: x.swap_dims(0, 1),
    "squeeze_dims": lambda x: x.unsqueeze(0).squeeze_dims([0]),
    "unsqueeze_dims": lambda x: x.unsqueeze_dims([0, 2]),
    "take": lambda x: x.take(IDX),
    "repeat_dim": lambda x: x.repeat_dim(1, 2),
    "repeat_interleave": lambda x: x.repeat_interleave(2, 1),
    "iter_dim": lambda x: next(x.iter_dim()),
    "roll": lambda x: x.roll(1, 1),
    "roll_dims": lambda x: x.roll_dims([1, 1], [1, 0]),
    "softmax": lambda x: x.softmax(0),
    "diag": lambda x: x[0].diag(),
    "cast": lambda x: x.astype("float64").astype(x.dtype),
    "copy_many_to": lambda x: Tensor.copy_many_to([x])[0],
    "tensordot": lambda x: x.tensordot(x.t(), 1),
    "einsum": lambda x: Tensor.einsum("ij,kj->ik", [x, x]),
    "layer_norm": lambda x: x.layer_norm(3, eps=0.2),
    "rms_norm": lambda x: x.rms_norm(3, eps=0.2),
}


def test_exhaustive_order_matrix():
    # BackendOp is the registry parsed by the Python binding.
    source = Path(__file__).parents[3] / "crates/rivet-core/src/backend.rs"
    registered = set(re.findall(r'=> "(\w+)"', source.read_text()))
    inventory = source.parents[1] / "tests/fixtures/autograd_inventory.txt"
    rust = {
        name
        for line in inventory.read_text().splitlines()
        if line.startswith(("rust primitive ", "rust composite "))
        for name in line.split()[2:]
        if name in registered
    }
    spatial = set(SPATIAL)
    x = Tensor(1.0)
    for order in (1, 2, 3, 10):
        assert {op for op in registered if x.supports_backward(op, order=order)} == set(
            OPS
        ) | rust | spatial
    with pytest.raises(ValueError):
        x.supports_backward("not_registered", order=2)


@pytest.mark.parametrize("op", sorted(OPS))
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_orders(op, dtype):
    rng = np.random.default_rng(123)
    x = Tensor.from_numpy(rng.uniform(0.2, 0.7, (3, 4)).astype(dtype)).t()
    u = Tensor.from_numpy(rng.normal(size=x.shape).astype(dtype))
    f = OPS[op]
    assert x.supports_backward(op) and x.supports_backward(op, order=2)
    for order in (0, -1):
        assert not x.supports_backward(op, order=order)
    for unsupported in ("float16", "bfloat16", "int32"):
        assert not x.supports_backward(op, unsupported, order=2)
    y, pb = vjp(f, x)
    seed = Tensor.from_numpy(np.asarray(rng.normal(size=y.shape), dtype=y.dtype))
    first = pb(seed)
    assert first.shape == x.shape and np.isfinite(first.numpy()).all()

    def project(t, g):
        return (vjp(f, t)[1](g) * u).sum()

    dx, dg = grad(project, (0, 1))(x, seed)
    for result in (dx, dg):
        assert np.isfinite(result.numpy()).all()
    seed_only = grad(lambda g: project(x, g))(seed)
    np.testing.assert_array_equal(dg.numpy(), seed_only.numpy())
    np.testing.assert_array_equal(
        dx.numpy(), grad(lambda t: project(t, seed))(x).numpy()
    )
    if dtype == "float64":
        h = 1e-5
        plus, minus = x + h * u, x - h * u
        tangent = (f(plus) - f(minus)) / (2 * h)
        hv = (vjp(f, plus)[1](seed) - vjp(f, minus)[1](seed)) / (2 * h)
        np.testing.assert_allclose(dg.numpy(), tangent.numpy(), rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(dx.numpy(), hv.numpy(), rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(
            (first * u).sum().item(),
            (tangent * seed).sum().item(),
            rtol=1e-5,
            atol=1e-7,
        )

    # Force live cotangents through both sides of the local transpose.
    def scaled(a):
        return (f(x * a.square()).square()).sum()

    a = Tensor(1.0, dtype=dtype)
    d2 = grad(grad(scaled))
    d3 = grad(d2)(a)
    assert np.isfinite(d3.item())
    if dtype == "float64":
        approx = (d2(a + h) - d2(a - h)) / (2 * h)
        np.testing.assert_allclose(d3.item(), approx.item(), rtol=1e-5, atol=1e-6)
    second = grad(lambda z: project(z, seed))
    third = grad(lambda t: second(t).sum())(x)
    assert third.shape == x.shape and third.dtype == x.dtype
    assert np.isfinite(third.numpy()).all()
    if dtype == "float64":
        delta = x.ones_like() * h
        reference = (second(x + delta) - second(x - delta)) / (2 * h)
        np.testing.assert_allclose(
            third.numpy(), reference.numpy(), rtol=1e-5, atol=1e-7
        )
