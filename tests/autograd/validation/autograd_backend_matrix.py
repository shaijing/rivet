"""Execute a public CPU signature for every differentiable backend entry.

Run in isolation by bench/validation/check_autograd_matrix.py.
The order fixtures also exercise alternate layouts and live seed histories.
"""

import json

import numpy as np
from test_autograd_orders import OPS, SPATIAL

from rivet import Tensor
from rivet import autograd as ad
from rivet import linalg as la

# Operator overloads exercise the public spelling of Rust shape variants.
ADDITIONAL = {
    "add": lambda x: x + x,
    "sub": lambda x: x - x.square(),
    "mul": lambda x: x * x,
    "div": lambda x: x / (1 + x),
    "broadcast_add": lambda x: x + x[0],
    "broadcast_sub": lambda x: x - x[0],
    "broadcast_mul": lambda x: x * x[0],
    "broadcast_div": lambda x: x / x[0],
    "broadcast_left": lambda x: x[0] + x,
    "broadcast_as": lambda x: x.broadcast_to((2, 4, 3)),
    "broadcast_matmul": lambda x: x.unsqueeze(0) @ x.t(),
    "expand": lambda x: x[:1].broadcast_to(x.shape),
    "flatten_from": lambda x: x.unsqueeze(1).flatten(1),
    "flatten_to": lambda x: x.unsqueeze(1).flatten(0, 1),
    "reshape_infer": lambda x: x.reshape((-1, 2)),
    "view_infer": lambda x: x.view((-1, 3)),
    "squeeze_all": lambda x: x.unsqueeze(1).squeeze(),
    "get": lambda x: x[0],
    "slice": lambda x: x[::2, 1:],
    "advanced_index": lambda x: x[
        Tensor([0, 2], dtype="int64"), Tensor([1, 0], dtype="int64")
    ],
    "repeat_interleave_counts": lambda x: x.repeat_interleave([2, 0, 1], 1),
    "tensordot_axes": lambda x: x.tensordot(x, ([1], [1])),
    "sum_all": lambda x: x.sum(),
    "sum_dims": lambda x: x.sum((0, 1)),
    "sum_keepdim": lambda x: x.sum(0, keepdim=True),
    "mean_all": lambda x: x.mean(),
    "mean_dims": lambda x: x.mean((0, 1)),
    "mean_keepdim": lambda x: x.mean(0, keepdim=True),
    "log_sum_exp_dims": lambda x: x.log_sum_exp((0, 1)),
    "log_sum_exp_keepdim": lambda x: x.log_sum_exp(0, keepdim=True),
}

# Use a separated real spectrum and a stable pivot pattern in both precisions.
MATRIX = {
    "addr": lambda x: la.addr(x, x[0], x[1]),
    "addmv": lambda x: la.addmv(x[0], x, x[1]),
    "addmm": lambda x: la.addmm(x, x, x),
    "batch_mv": lambda x: la.batch_mv(x.unsqueeze(0), x[0]),
    "batch_addmv": lambda x: la.batch_addmv(x[1].unsqueeze(0), x.unsqueeze(0), x[0]),
    "addbmm": lambda x: la.addbmm(x, x.unsqueeze(0), x.unsqueeze(0)),
    "baddbmm": lambda x: la.baddbmm(x.unsqueeze(0), x.unsqueeze(0), x),
    "batched_addmm": lambda x: la.batched_addmm(
        x.unsqueeze(0), x.unsqueeze(0), x.unsqueeze(0)
    ),
    "gram": la.gram,
    "gram_update": lambda x: la.gram_update(x, x),
    "symmetric_rank1_update": lambda x: la.symmetric_rank1_update(x, x[0]),
    "symmetric_rank2_update": lambda x: la.symmetric_rank2_update(x, x[0], x[1]),
    "symmetric_rank2k_update": lambda x: la.symmetric_rank2k_update(x, x, x.t()),
    "symmetric_matmul": lambda x: la.symmetric_matmul(x, x),
    "symmetric_matmul_with_side": lambda x: la.symmetric_matmul(x, x, side="right"),
    "symmetric_mv": lambda x: la.symmetric_mv(x, x[0]),
    "triangular_mv": lambda x: la.triangular_mv(x, x[0]),
    "triangular_matmul": lambda x: la.triangular_matmul(x, x),
    "triangular_matmul_with_options": lambda x: la.triangular_matmul(
        x, x, transpose=True, side="right"
    ),
    "triangular_solve": lambda x: la.triangular_solve(x, x.t()),
    "triangular_solve_with_options": lambda x: la.triangular_solve(
        x, x, upper=True, side="right"
    ),
    "batch_triangular_solve": lambda x: la.batch_triangular_solve(
        x, x.t().unsqueeze(0)
    ),
    "batch_triangular_solve_vector": lambda x: la.batch_triangular_solve_vector(x, x),
    "matrix_copy": lambda x: la.matrix_copy(x, transpose=True),
    "matrix_exp": la.matrix_exp,
    "matrix_power": lambda x: la.matrix_power(x, 3),
    "cholesky": lambda x: la.cholesky(x @ x.t()),
    "cholesky_solve": lambda x: la.cholesky_solve(x.tril(), x),
    "solve": lambda x: la.solve(x, x[0]),
    "solve_with_options": lambda x: la.solve(x, x[1].square(), transpose=True),
    "sparse_solve": lambda x: la.sparse_solve(
        x.flatten_all(), np.array([0, 1, 0, 1]), np.array([0, 2, 4]), x[0]
    ),
    "det": la.det,
    "slogdet": lambda x: la.slogdet(x)[1],
    "inverse": la.inverse,
    "pinv": la.pinv,
    "lstsq": lambda x: la.lstsq(x, x[0]),
    "qr": lambda x: la.qr(x)[1],
    "lu": lambda x: la.lu(x)[2],
    "svd": lambda x: la.svd(x)[1],
    "svdvals": la.svdvals,
    "eig": lambda x: la.eig(x)[0],
    "eigh": lambda x: la.eigh(x + x.t())[0],
    "eigvalsh": lambda x: la.eigvalsh(x + x.t()),
}


def fixtures(dtype):
    rng = np.random.default_rng(428)
    x = Tensor.from_numpy(rng.uniform(0.2, 0.7, (3, 4)).astype(dtype)).t()
    for name, fn in (OPS | ADDITIONAL).items():
        yield name, x, fn
    for name, (shape, fn) in SPATIAL.items():
        yield name, Tensor.from_numpy(rng.normal(size=shape).astype(dtype)), fn
    matrix = Tensor([[2.0, 0.25], [0.5, 3.0]], dtype=dtype)
    for name, fn in MATRIX.items():
        yield name, matrix, fn


def check(name, x, fn):
    rng = np.random.default_rng(831)
    dtype = x.dtype
    out_dtype = "float64" if name in ("quantile", "percentile") else dtype
    tol = 5e-5 if dtype == "float32" else 2e-10

    def compare(value, reference):
        actual = value.numpy()
        expected = reference.numpy()
        assert np.isfinite(actual).all() and np.isfinite(expected).all()
        np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol, strict=True)

    def direction(shape):
        return Tensor.from_numpy(rng.uniform(-0.5, 0.5, shape).astype(dtype))

    d = direction(x.shape)
    y = fn(x)
    assert y.dtype == out_dtype
    value, jv = ad.jvp(fn, x, d)
    compare(value, y)
    value, push = ad.linearize(fn, x)
    compare(value, y)
    measured, stats = push.apply_with_stats(d)
    assert stats.local_transposes == [] and stats.basis_rows == 0
    compare(measured, jv)
    value, pull = ad.vjp(fn, x)
    compare(value, y)
    seed = direction(y.shape).astype(out_dtype)
    grad = pull(seed)
    assert grad.shape == x.shape and grad.dtype == dtype
    compare((jv * seed).sum().astype(dtype), (grad * d).sum())
    if dtype == "float64":
        # Check every tangent element and each pullback component independently.
        def difference(v):
            h = 1e-5
            return (fn(x + v * h).numpy() - fn(x - v * h).numpy()) / (2 * h)

        np.testing.assert_allclose(jv.numpy(), difference(d), rtol=1e-5, atol=1e-7)
        numeric_grad = np.empty(x.shape)
        for i in np.ndindex(x.shape):
            unit = np.zeros(x.shape)
            unit[i] = 1.0
            numeric_grad[i] = np.vdot(difference(Tensor.from_numpy(unit)), seed.numpy())
        np.testing.assert_allclose(grad.numpy(), numeric_grad, rtol=1e-5, atol=1e-7)

    try:
        pull(Tensor.ones((19,), dtype=out_dtype))
    except ad.AutogradError as exc:
        assert exc.kind == "SeedMismatch"
    else:
        raise AssertionError(f"{name} accepted a wrong seed shape")

    other = x + 0.001 * d
    compare(ad.vmap(fn)(Tensor.stack([x, other])), Tensor.stack([y, fn(other)]))
    zero = Tensor(0.0, dtype=dtype)
    one = Tensor(1.0, dtype=dtype)

    def loss(t):
        return (fn(x + t * d) ** 3).sum().astype(dtype)

    def forward(g):
        return lambda t: ad.jvp(g, t, one)[1]

    f, r = loss, loss
    for order in range(1, 4):
        prior = r
        f, r = forward(f), ad.grad(r)
        expected = r(zero)
        compare(f(zero), expected)
        assert abs(expected.item()) > 1e-8, (name, dtype, order)
        if dtype == "float64":
            h = 1e-5
            numeric = (prior(zero + h) - prior(zero - h)) / (2 * h)
            np.testing.assert_allclose(
                expected.item(), numeric.item(), rtol=1e-5, atol=1e-6
            )
    return y.numpy(), jv.numpy(), grad.numpy()


def forward_only(dtype):
    """Use valid integer or mask inputs where the CPU float kernel is absent."""
    values = np.array([0.0, 1.0, 2.0], dtype=dtype)
    x = Tensor.from_numpy(values)
    idx = Tensor([0, 1, 2], dtype="int64")
    mask = Tensor([0, 1, 1], dtype="uint8")
    for name, compare in [
        ("eq", np.equal),
        ("ne", np.not_equal),
        ("lt", np.less),
        ("le", np.less_equal),
        ("gt", np.greater),
        ("ge", np.greater_equal),
    ]:
        yield name, getattr(x, name)(x.ones_like()), compare(values, 1)
    yield "argmin", x.argmin(0), np.argmin(values)
    yield "argmax", x.argmax(0), np.argmax(values)
    yield "full", Tensor.full((3,), 2, dtype=dtype), [2] * 3
    yield "full_like", x.full_like(2), [2] * 3
    yield "arange", Tensor.arange(3, dtype=dtype), values
    yield "eye", Tensor.eye(2, dtype=dtype), np.eye(2)
    yield "linspace", Tensor.linspace(0, 2, 3, dtype=dtype), values
    yield "logspace", Tensor.logspace(0, 2, 3, dtype=dtype), [1, 10, 100]
    yield "tril_mask", Tensor.tril_mask((2, 2)), [[0, 1], [0, 0]]
    yield "triu_mask", Tensor.triu_mask((2, 2)), [[0, 0], [1, 0]]
    for name in ("is_nan", "is_inf", "is_finite"):
        yield name, getattr(x, name)(), [int(name == "is_finite")] * 3
    yield "is_close", x.is_close(x), [1] * 3
    yield "all_close", x.all_close(x), True
    yield "contains_nan", x.contains_nan(), False
    yield "argwhere", x.argwhere(), [[1], [2]]
    yield "nonzero", x.nonzero(), ([1, 2],)
    yield "argsort", x.argsort(), values
    yield "argtopk", x.argtopk(2), [2, 1]
    yield "unique_with_counts", x.unique_with_counts(), (values, [1] * 3)
    yield "histogram", x.histogram(2), ([1, 2], values)
    yield "to_mask", x.to_mask(), [0, 1, 1]
    yield "quantize", x.quantize(0.5), [0, 2, 4]
    yield "dequantize", x.quantize(0.5).dequantize(0.5, dtype=dtype), values
    q, s, z = x.quantize_dynamic()
    yield (
        "quantize_dynamic",
        q.dequantize(s, z, dtype=dtype),
        np.array([0, 128, 255]) * (2 / 255),
    )
    yield "all", mask.all(), False
    yield "any", mask.any(), True
    yield "logical_not", mask.logical_not(), [1, 0, 0]
    for name in ("logical_and", "logical_or", "logical_xor"):
        yield (
            name,
            getattr(mask, name)(mask),
            [0, 0, 0] if name == "logical_xor" else [0, 1, 1],
        )
    yield "lengths_to_mask", idx.lengths_to_mask(), [[0, 0], [1, 0], [1, 1]]
    yield "bincount", idx.bincount(), [1] * 3
    yield "one_hot", idx.one_hot(3, dtype=dtype), np.eye(3)
    yield "one_hot_fill", idx.one_hot_fill(3, 2, 0, dtype=dtype), 2 * np.eye(3)
    yield "bitwise_not", idx.bitwise_not(), ~values.astype(int)
    for suffix in ("and", "or", "xor", "left_shift", "right_shift"):
        name = "bitwise_" + suffix
        np_fn = getattr(np, suffix if suffix.endswith("shift") else name)
        yield name, getattr(idx, name)(1), np_fn(values.astype(int), 1)
    for name, fn in {
        "floor": Tensor.floor,
        "ceil": Tensor.ceil,
        "round": Tensor.round,
        "trunc": Tensor.trunc,
        "round_to": lambda t: t.round_to(1),
        "sign": Tensor.sign,
        "remainder": lambda t: t.remainder(2),
        "floor_divide": lambda t: t.floor_divide(2),
        "fmod": lambda t: t.fmod(2),
    }.items():
        sample = np.array([-1.23, 0.12, 2.34], dtype=dtype)
        subject = Tensor.from_numpy(sample)
        if name == "round_to":
            expected = sample.round(1)
        elif name in ("fmod", "floor_divide", "remainder"):
            expected = getattr(np, name)(sample, 2)
        else:
            expected = getattr(np, name)(sample)
        try:
            ad.jvp(fn, subject, subject)
        except ad.AutogradError as exc:
            assert exc.kind == "BackwardUnsupported"
        else:
            raise AssertionError(f"{name} accepted a tracked input")
        yield name, fn(subject), expected
    # Random results are checked against deterministic replay, not another RNG.
    for name, draw in {
        "rand": lambda: Tensor.rand((3,), dtype=dtype, seed=17),
        "randn": lambda: Tensor.randn((3,), dtype=dtype, seed=17),
        "rand_like": lambda: x.rand_like(seed=17),
        "randn_like": lambda: x.randn_like(seed=17),
        "randint": lambda: Tensor.randint(0, 7, (3,), seed=17),
        "randperm": lambda: Tensor.randperm(3, seed=17),
        "categorical": lambda: x.categorical(seed=17),
        "multinomial": lambda: x.multinomial(2, seed=17),
    }.items():
        yield name, draw(), draw().numpy()


def run():
    if not __debug__:
        raise RuntimeError("Run the backend matrix without -O")
    registry = ad.PrimitiveRegistry()
    result = {}
    reference = {}
    for dtype in ("float64", "float32"):
        claims = {
            name: reverse for name, _, reverse in registry.backend_capabilities(dtype)
        }
        measured = {}
        for name, x, fn in fixtures(dtype):
            try:
                assert name not in measured
                output = check(name, x, fn)
                if dtype == "float64":
                    reference[name] = output
                else:
                    for actual, ref in zip(output, reference[name], strict=True):
                        np.testing.assert_allclose(actual, ref, rtol=5e-5, atol=5e-5)
                measured[name] = True
            except Exception as exc:
                exc.add_note(f"{dtype}/{name}")
                raise
        for name, actual, expected in forward_only(dtype):
            assert name not in measured
            if not isinstance(actual, tuple):
                actual, expected = (actual,), (expected,)
            for v, ref in zip(actual, expected, strict=True):
                if isinstance(v, Tensor):
                    assert not v.requires_grad
                    v = v.numpy()
                assert np.isfinite(v).all()
                np.testing.assert_allclose(v, ref, atol=1e-6, rtol=1e-6, err_msg=name)
            measured[name] = False
        assert measured == claims, measured.items() ^ claims.items()
        result[dtype] = measured
    return result


if __name__ == "__main__":
    print(json.dumps(run()))
