"""Cross-check the public catalogue against the compiler and device APIs."""

from pathlib import Path

import numpy as np
import pytest

import rivet.linalg as la
from rivet import Tensor
from rivet.autograd import (
    BackendRegistry,
    Expr,
    OpKind,
    Primitive,
    PrimitiveDefinition,
    PrimitiveRegistry,
    TensorSpec,
    make_ir,
)


def test_all_operations_and_rules_have_a_canonical_identity():
    r = PrimitiveRegistry()
    rows = r.operation_catalog()
    assert {row.kind for row in rows} == set(OpKind.all())
    assert [(row.name, row.forward, row.backward) for row in rows if row.backend] == (
        r.backend_capabilities("float32")
    )
    for row in rows:
        assert OpKind(row.name) == row.kind
        assert row.kind.schema.kind == row.kind
        assert row.kind.name == row.kind.schema.name
        if row.kind.schema.implementation == "runtime_only":
            assert not row.rules and row.restriction("infer")
        elif row.kind.schema.category != "Structural":
            assert {rule.kind for rule in row.rules} == set(row.kind.leaves)
    for rule in r.capability_matrix():
        assert rule.kind == OpKind(rule.name)
        assert rule.kind.schema.dialect
    assert r.operation("broadcast_add").kind == Primitive("add").kind
    assert r.operation("add_scalar").kind.kernel_kind == OpKind("add")
    assert r.operation("scan").forward is None
    assert r.operation("scan").restriction("cuda")
    assert r.operation("svd").kind.schema.results == (3, 3)
    assert r.operation("index_add").tensor_arity == (3, 3)
    assert OpKind("index_add").dialect_for(1) == "rivet.index"
    assert OpKind("index_add").dialect_for(2) == "rivet.indexed_add"
    assert OpKind("call").schema.accepts(0, 0)
    assert r.operation("sin", "int64").restriction("infer")
    assert r.operation("add", "float16").restriction("native")
    with pytest.raises(ValueError):
        r.operation("not_registered")
    with pytest.raises(ValueError):
        r.operation_catalog(order=0)


def test_static_contracts():
    import rivet as rv

    assert rv.ops.get("broadcast_add") == OpKind("add")
    assert "broadcast_add" in OpKind("add").aliases
    assert OpKind.indexed("gather", transpose=True) == OpKind("scatter_add")
    assert OpKind("index_add") in rv.ops.list(dialect="rivet.index")
    assert OpKind("sum") in rv.ops.list(category="reduction", kernel="Reduction")
    assert not OpKind("meshgrid").schema.accepts(2, 1)
    assert not OpKind("stack_padded").schema.accepts(0, 1)
    assert OpKind("copy_many_to").schema.signature.accepts(0, 0)
    assert not OpKind("copy_many_to").schema.signature.accepts(2, 3)
    assert OpKind("index_add").schema.device_signature.accepts(3, 1)
    assert OpKind("reshape").schema.attributes[0].name == "shape"
    assert OpKind("reshape").schema.memory == "MayAlias"
    assert OpKind("matmul") in OpKind("conv2d").schema.optional_dependencies
    assert OpKind("rsqrt") in OpKind("div").dependents(transitive=True)
    assert OpKind("rsqrt").depends_on(OpKind("div"))
    assert not OpKind("div").depends_on(OpKind("rsqrt"))
    assert "commutative" in OpKind("add").schema.traits
    for kind in OpKind.all():
        schema = kind.schema
        assert kind.has_device_api == (schema.device_signature is not None)
        assert kind.is_staged == (schema.runtime_reason is None)
        assert set(schema.dependencies) == set(
            schema.required_dependencies + schema.optional_dependencies
        )
        for name, (lo, hi) in schema.dialect_forms:
            assert kind.dialect_for(lo) == name
            if hi is not None:
                assert kind.dialect_for(hi) == name


def _migrated_composites():
    x = TensorSpec((2,))
    m = TensorSpec((2, 2))
    b3 = TensorSpec((2, 2, 2))
    idx = Tensor([1, 0], dtype="int64")
    return {
        "view": (lambda a: a.view((1, 2)), [x]),
        "view_infer": (lambda a: a.view_infer((-1, 1)), [x]),
        "expand": (lambda a: a.expand((3, 2)), [x]),
        "broadcast_left": (lambda a: a.broadcast_left((3,)), [x]),
        "flatten": (lambda a: a.flatten(), [x]),
        "flatten_all": (lambda a: a.flatten_all(), [x]),
        "flatten_from": (lambda a: a.flatten_from(0), [x]),
        "flatten_to": (lambda a: a.flatten_to(-1), [x]),
        "squeeze": (lambda a: a.squeeze(0), [x]),
        "squeeze_all": (lambda a: a.squeeze_all(), [x]),
        "unsqueeze": (lambda a: a.unsqueeze(-1), [x]),
        "squeeze_dims": (lambda a: a.squeeze_dims([0]), [x]),
        "unsqueeze_dims": (lambda a: a.unsqueeze_dims([0, -1]), [x]),
        "swap_dims": (lambda a: a.swap_dims(0, 1), [m]),
        "movedim": (lambda a: a.movedim(0, 1), [m]),
        "movedims": (lambda a: a.movedims([0], [1]), [m]),
        "repeat": (lambda a: a.repeat((2, 3)), [x]),
        "repeat_dim": (lambda a: a.repeat_dim(0, 2), [x]),
        "repeat_interleave": (lambda a: a.repeat_interleave(2, 0), [x]),
        "repeat_interleave_counts": (lambda a: a.repeat_interleave_counts(idx, 0), [x]),
        "flip": (lambda a: a.flip([0]), [x]),
        "roll": (lambda a: a.roll(1, 0), [x]),
        "roll_dims": (lambda a: a.roll_dims([1], [0]), [x]),
        "narrow": (lambda a: a.narrow(0, 1, 1), [x]),
        "get": (lambda a: a.get(0), [x]),
        "get_on_dim": (lambda a: a.get_on_dim(0, 1), [x]),
        "unfold": (lambda a: a.unfold(0, 2, 1), [x]),
        "slice": (lambda a: a[::-1], [x]),
        "split": (lambda a: a.split(1), [x]),
        "chunk": (lambda a: a.chunk(2), [x]),
        "split_with_sizes": (lambda a: a.split_with_sizes([1, 1]), [x]),
        "iter_dim": (lambda a: a.iter_dim(), [x]),
        "diagonal": (lambda a: a.diagonal(), [m]),
        "diag": (lambda a: a.diag(), [x]),
        "trace": (lambda a: a.trace(), [m]),
        "cat": (lambda a, b: Expr.cat([a, b]), [x, x]),
        "stack": (lambda a, b: Expr.stack([a, b]), [x, x]),
        "pad_constant": (lambda a: a.pad_constant([(1, 2)], 2.0), [x]),
        "pad": (lambda a: a.pad([(1, 1)], "edge"), [x]),
        "pad_with_zeros": (lambda a: a.pad_with_zeros(0, 1, 2), [x]),
        "pad_with_same": (lambda a: a.pad_with_same(0, 1, 2), [x]),
        "stack_padded": (lambda a, b: Expr.stack_padded([a, b], [3], 0.0), [x, x]),
        "pad_sequence": (lambda a, b: Expr.pad_sequence([a, b]), [x, x]),
        "affine": (lambda a: a.affine(2.0, 1.0), [x]),
        "elu": (lambda a: a.elu(1.2), [x]),
        "powi_scalar": (lambda a: a.powi_scalar(3), [x]),
        "nan_to_num": (lambda a: a.nan_to_num(), [x]),
        "clamp": (lambda a: a.clamp(0.0, 1.0), [x]),
        "clamp_min": (lambda a: a.clamp_min(0.0), [x]),
        "clamp_max": (lambda a: a.clamp_max(1.0), [x]),
        "tril": (lambda a: a.tril(), [m]),
        "triu": (lambda a: a.triu(), [m]),
        "norm": (lambda a: a.norm(), [x]),
        "norm_l1": (lambda a: a.norm_l1(), [x]),
        "mask_fill": (lambda a, b: a.mask_fill(b, 2.0), [x, TensorSpec((2,), "uint8")]),
        "masked_sum": (lambda a, b: a.masked_sum(b), [x, TensorSpec((2,), "uint8")]),
        "masked_mean": (lambda a, b: a.masked_mean(b), [x, TensorSpec((2,), "uint8")]),
        "nan_min": (lambda a: a.nan_min(0), [x]),
        "nan_max": (lambda a: a.nan_max(0), [x]),
        "nan_sum": (lambda a: a.nan_sum(0), [x]),
        "nan_mean": (lambda a: a.nan_mean(0), [x]),
        "prod": (lambda a: a.prod(), [x]),
        "cumsum": (lambda a: a.cumsum(0), [x]),
        "cumprod": (lambda a: a.cumprod(0), [x]),
        "take": (lambda a: a.take(idx, 0), [x]),
        "embedding": (lambda a: a.embedding(idx), [m]),
        "gather_nd": (lambda a: a.gather_nd(idx), [m]),
        "mask_select": (lambda a: a.mask_select(Tensor([1, 0], dtype="uint8")), [x]),
        "slice_scatter": (lambda a, b: a.slice_scatter(b, 0, 0), [x, x]),
        "slice_scatter0": (lambda a, b: a.slice_scatter0(b, 0), [x, x]),
        "slice_assign": (lambda a, b: a.slice_assign(slice(None), b), [x, x]),
        "slice_fill": (lambda a: a.slice_fill(slice(None), 1.0), [x]),
        "select_assign": (lambda a, b: a.select_assign(idx, b, 0), [x, x]),
        "scatter": (lambda a, b: a.scatter(idx, b, 0), [x, x]),
        "scatter_nd": (lambda a, b: a.scatter_nd(idx, b), [m, TensorSpec(())]),
        "tensordot_axes": (lambda a, b: a.tensordot_axes(b, 1), [m, m]),
        "tensordot": (lambda a, b: a.tensordot(b, [1], [0]), [m, m]),
        "einsum": (lambda a, b: Expr.einsum("ij,jk->ik", [a, b]), [m, m]),
        "outer": (lambda a, b: a.outer(b), [x, x]),
        "gram": (lambda a: a.gram(), [m]),
        "cov": (lambda a: a.cov(), [m]),
        "batch_mv": (lambda a, b: a.batch_mv(b), [m, x]),
        "cross": (lambda a, b: a.cross(b), [TensorSpec((3,)), TensorSpec((3,))]),
        "addmm": (lambda a, b, c: a.addmm(b, c), [m, m, m]),
        "addmv": (lambda a, b, c: a.addmv(b, c), [x, m, x]),
        "addr": (lambda a, b, c: a.addr(b, c), [m, x, x]),
        "baddbmm": (lambda a, b, c: a.baddbmm(b, c), [b3, b3, b3]),
        "addbmm": (lambda a, b, c: a.addbmm(b, c), [m, b3, b3]),
        "batched_addmm": (lambda a, b, c: a.batched_addmm(b, c), [b3, b3, b3]),
        "batch_addmv": (lambda a, b, c: a.batch_addmv(b, c), [m, b3, m]),
        "matrix_copy": (lambda a: a.matrix_copy(), [m]),
        "gram_update": (lambda a, b: a.gram_update(b), [m, m]),
        "symmetric_rank1_update": (lambda a, b: a.symmetric_rank1_update(b), [m, x]),
        "symmetric_rank2_update": (
            lambda a, b, c: a.symmetric_rank2_update(b, c),
            [m, x, x],
        ),
        "symmetric_rank2k_update": (
            lambda a, b, c: a.symmetric_rank2k_update(b, c),
            [m, m, m],
        ),
        "symmetric_matmul": (lambda a, b: a.symmetric_matmul(b), [m, m]),
        "symmetric_matmul_with_side": (
            lambda a, b: a.symmetric_matmul_with_side(b),
            [m, m],
        ),
        "symmetric_mv": (lambda a, b: a.symmetric_mv(b), [m, x]),
        "triangular_matmul": (lambda a, b: a.triangular_matmul(b), [m, m]),
        "triangular_matmul_with_options": (
            lambda a, b: a.triangular_matmul_with_options(b),
            [m, m],
        ),
        "triangular_mv": (lambda a, b: a.triangular_mv(b), [m, x]),
        "sort": (lambda a: a.sort(), [x]),
        "sort_with_indices": (lambda a: a.sort_with_indices(), [x]),
        "topk": (lambda a: a.topk(1), [x]),
        "topk_with_indices": (lambda a: a.topk_with_indices(1), [x]),
        "cummin": (lambda a: a.cummin(0), [x]),
        "cummax": (lambda a: a.cummax(0), [x]),
        "min_with_indices": (lambda a: a.min_with_indices(), [x]),
        "max_with_indices": (lambda a: a.max_with_indices(), [x]),
        "median_with_indices": (lambda a: a.median_with_indices(), [x]),
        "median": (lambda a: a.median(), [x]),
        "quantile": (lambda a: a.quantile(0.25), [x]),
        "percentile": (lambda a: a.percentile(25.0), [x]),
        "fft": (lambda a: a.fft(), [x]),
        "ifft": (lambda a: a.ifft(), [m]),
        "rfft": (lambda a: a.rfft(), [x]),
        "irfft": (lambda a: a.irfft(), [m]),
        "fft_complex": (lambda a: a.fft_complex(), [m]),
        "stft": (lambda a: a.stft(2), [x]),
        "powi": (lambda a: a.powi(idx), [x]),
        "advanced_index": (lambda a: a.advanced_index(idx), [x]),
        "copy_to": (lambda a: a.copy_to("cpu"), [x]),
        "to_device": (lambda a: a.to_device("cpu"), [x]),
        "copy_many_to": (lambda a, b: Expr.copy_many_to([a, b], "cpu"), [x, x]),
        "avg_pool2d": (lambda a: a.avg_pool2d(2), [TensorSpec((1, 2, 2))]),
        "adaptive_avg_pool2d": (
            lambda a: a.adaptive_avg_pool2d(1),
            [TensorSpec((1, 2, 2))],
        ),
        "max_pool2d": (lambda a: a.max_pool2d(2), [TensorSpec((1, 2, 2))]),
        "adaptive_max_pool2d": (
            lambda a: a.adaptive_max_pool2d(1),
            [TensorSpec((1, 2, 2))],
        ),
        "interpolate1d": (lambda a: a.interpolate1d(4), [TensorSpec((1, 3))]),
        "upsample_nearest1d": (lambda a: a.upsample_nearest1d(4), [TensorSpec((1, 3))]),
        "interpolate2d": (lambda a: a.interpolate2d(4), [TensorSpec((1, 2, 2))]),
        "upsample_nearest2d": (
            lambda a: a.upsample_nearest2d(4),
            [TensorSpec((1, 2, 2))],
        ),
        "upsample_bilinear2d": (
            lambda a: a.upsample_bilinear2d(3),
            [TensorSpec((1, 2, 2))],
        ),
        "fold": (lambda a: a.fold(0, 3, 1), [m]),
        "fold2d": (lambda a: a.fold2d(2, 1), [TensorSpec((1, 4))]),
        "conv1d": (
            lambda a, b: a.conv1d(b),
            [TensorSpec((1, 3)), TensorSpec((1, 1, 2))],
        ),
        "conv_transpose1d": (
            lambda a, b: a.conv_transpose1d(b),
            [TensorSpec((1, 3)), TensorSpec((1, 1, 2))],
        ),
        "conv_transpose2d": (
            lambda a, b: a.conv_transpose2d(b),
            [TensorSpec((1, 2, 2)), TensorSpec((1, 1, 2, 2))],
        ),
        "grid_sample_2d": (
            lambda a, b: a.grid_sample_2d(b),
            [TensorSpec((1, 2, 2)), TensorSpec((1, 1, 2))],
        ),
        "qr": (lambda a: a.qr(), [m]),
        "lu": (lambda a: a.lu(), [m]),
        "eigh": (lambda a: a.eigh(), [m]),
        "eig": (lambda a: a.eig(), [m]),
        "svd": (lambda a: a.svd(), [m]),
        "slogdet": (lambda a: a.slogdet(), [m]),
        "matrix_exp": (lambda a: a.matrix_exp(), [m]),
        "det": (lambda a: a.det(), [m]),
        "pinv": (lambda a: a.pinv(), [m]),
        "cholesky": (lambda a: a.cholesky(), [m]),
        "inverse": (lambda a: a.inverse(), [m]),
        "svdvals": (lambda a: a.svdvals(), [m]),
        "eigvalsh": (lambda a: a.eigvalsh(), [m]),
        "matrix_power": (lambda a: a.matrix_power(3), [m]),
        "lstsq": (lambda a, b: a.lstsq(b), [m, m]),
        "solve_with_options": (lambda a, b: a.solve_with_options(b), [m, m]),
        "solve": (lambda a, b: a.solve(b), [m, m]),
        "sparse_solve": (
            lambda a, b: a.sparse_solve(idx, Tensor([0, 1, 2], dtype="int64"), b),
            [x, x],
        ),
        "batch_triangular_solve": (lambda a, b: a.batch_triangular_solve(b), [m, m]),
        "batch_triangular_solve_vector": (
            lambda a, b: a.batch_triangular_solve_vector(b),
            [m, x],
        ),
        "triangular_solve_with_options": (
            lambda a, b: a.triangular_solve_with_options(b),
            [m, m],
        ),
        "triangular_solve": (lambda a, b: a.triangular_solve(b), [m, m]),
        "cholesky_solve": (lambda a, b: a.cholesky_solve(b), [m, m]),
    }


def test_registered_dependencies_cover_real_decompositions():
    x = TensorSpec((2,))
    examples = {
        **_migrated_composites(),
        "square": (lambda a: a.square(), [x]),
        "silu": (lambda a: a.silu(), [x]),
        "gelu": (lambda a: a.gelu(), [x]),
        "relu": (lambda a: a.relu(), [x]),
        "leaky_relu": (lambda a: a.leaky_relu(), [x]),
        "normalize": (lambda a: a.normalize(), [x]),
        "vector_norm": (lambda a: a.vector_norm(), [x]),
        "cosine_similarity": (lambda a, b: a.cosine_similarity(b), [x, x]),
        "softmax": (lambda a: a.softmax(), [x]),
        "log_softmax": (lambda a: a.log_softmax(), [x]),
        "masked_softmax": (
            lambda a, m: a.masked_softmax(m),
            [x, TensorSpec((2,), "uint8")],
        ),
        "log_sum_exp": (lambda a: a.log_sum_exp(), [x]),
        "log_sum_exp_keepdim": (lambda a: a.log_sum_exp(0, keepdim=True), [x]),
        "log_sum_exp_dims": (lambda a: a.log_sum_exp([0]), [x]),
        "gt": (lambda a, b: a.gt(b), [x, x]),
        "tan": (lambda a: a.tan(), [x]),
        "var": (lambda a: a.var(), [x]),
        "std": (lambda a: a.std(), [x]),
        "var_mean": (lambda a: a.var_mean(), [x]),
        "std_mean": (lambda a: a.std_mean(), [x]),
        "layer_norm": (lambda a, w, b: a.layer_norm(2, w, b), [x, x, x]),
        "rms_norm": (lambda a, w: a.rms_norm(2, w), [x, x]),
        "gelu_erf": (lambda a: a.gelu_erf(), [x]),
        "recip": (lambda a: a.recip(), [x]),
        "rsqrt": (lambda a: a.rsqrt(), [x]),
        "add_scalar": (lambda a: a + 2, [x]),
        "sub_scalar": (lambda a: a - 2, [x]),
        "mul_scalar": (lambda a: a * 2, [x]),
        "div_scalar": (lambda a: a / 2, [x]),
        "rsub_scalar": (lambda a: 2 - a, [x]),
        "rdiv_scalar": (lambda a: 2 / a, [x]),
        "lt_scalar": (lambda a: a.lt_scalar(1), [x]),
        "atan2_scalar": (lambda a: a.atan2_scalar(1), [x]),
        "hypot_scalar": (lambda a: a.hypot_scalar(1), [x]),
        "beta": (lambda a, b: a.beta(b), [x, x]),
        "weighted_squared_error": (
            lambda a, b, c: a.weighted_squared_error(b, c),
            [x, x, x],
        ),
        "meshgrid": (lambda a, b: Expr.meshgrid([a, b]), [x, x]),
        "cartesian_grid": (lambda a, b: Expr.cartesian_grid([a, b]), [x, x]),
        "conv2d": (
            lambda a, w, b: a.conv2d(w, b, padding=1, groups=2),
            [TensorSpec((1, 2, 4, 4)), TensorSpec((2, 1, 3, 3)), x],
        ),
    }
    assert set(examples) == {
        k.name for k in OpKind.all() if k.schema.implementation == "composite"
    }
    for name in ("add_scalar", "sub_scalar", "mul_scalar", "rsub_scalar"):
        program = make_ir(examples[name][0], TensorSpec((2,), "int64"))
        PrimitiveDefinition.decomposition(OpKind(name), 1, program)
    for name, (callback, specs) in examples.items():
        kind = OpKind(name)
        p = make_ir(callback, *specs)
        definition = PrimitiveDefinition.decomposition(kind, 1, p)
        assert definition.kind == kind
        for q in [p, p.freeze(), p.freeze(cse=True)]:
            for op in q.operations:
                assert op.kind in kind.leaves
                assert op.kind.schema.accepts(len(op.operands), len(op.results))
                assert op.kind.dialect_for(len(op.operands)) in q.pliron_ir()
    with pytest.raises(ValueError, match="undeclared dependency"):
        PrimitiveDefinition.decomposition(
            OpKind("square"), 1, make_ir(lambda a: a.sin(), x)
        )


def test_atomic_registration_and_local_extension_names():
    r = PrimitiveRegistry()
    b = BackendRegistry()
    x = Tensor(3.0)
    f = make_ir(lambda a: a.square(), x)
    alt = make_ir(lambda a: a.powf(2), x)
    old = r.register("square", 1, f)
    assert r.get(old).kind is None
    typed = PrimitiveDefinition.decomposition(OpKind("square"), 2, f)
    with pytest.raises(ValueError, match="signature"):
        r.register_primitive(
            typed,
            backends=b,
            lowerings={"interpreter": alt, "native": make_ir(lambda a: (a, a), x)},
        )
    assert r.resolve(old)(x).item() == 9
    new = r.register_primitive(typed, backends=b, lowerings={"interpreter": alt})
    assert new.identity == old.identity
    with pytest.raises(ValueError, match="stale"):
        r.get(old)
    definition = r.get(new)
    assert definition.kind == OpKind("square")
    assert b.lower("interpreter", definition).fingerprint == alt.freeze().fingerprint
    assert b.lower("native", definition).fingerprint == f.freeze().fingerprint
    assert b.compile_primitive("interpreter", definition)(x).item() == 9
    with pytest.raises(ValueError, match="together"):
        r.register_primitive(typed, lowerings={})


def test_catalogue_documentation_is_current():
    path = Path(__file__).resolve().parents[3] / "docs/autograd/operation-catalog.md"
    assert path.read_text() == PrimitiveRegistry().operation_matrix_markdown()


@pytest.mark.parametrize("name", ["index_add", "scatter_add"])
def test_index_forms_keep_distinct_static_rules(name):
    rules = PrimitiveRegistry().operation(name).rules
    assert [(r.arity, r.linearize, r.batching, r.jet) for r in rules] == [
        (1, "Direct", "Index", "Linear"),
        (2, "Direct", "IndexedAdd", "Sum"),
    ]


def _migration_cases():
    cases = _migrated_composites()
    for name in [
        "log1p",
        "expm1",
        "asin",
        "acos",
        "atan",
        "sinh",
        "cosh",
        "asinh",
        "acosh",
        "atanh",
        "deg2rad",
        "rad2deg",
        "softplus",
        "copy",
        "contiguous",
        "force_contiguous",
    ]:
        cases[name] = (lambda a, op=name: getattr(a, op)(), [TensorSpec((2,))])
    return cases


def _eager_reference(name, f, xs):
    # Some eager functions are namespace functions or overload an axis argument.
    idx = Tensor([1, 0], dtype="int64")
    overrides = {
        "view_infer": lambda a: a.view((-1, 1)),
        "expand": lambda a: a.broadcast_to((3, 2)),
        "broadcast_left": lambda a: a.broadcast_to((3, 2)),
        "flatten_from": lambda a: a.flatten(0),
        "flatten_to": lambda a: a.flatten(end_dim=-1),
        "squeeze_all": lambda a: a.squeeze(),
        "repeat_interleave_counts": lambda a: a.repeat_interleave(idx, 0),
        "get": lambda a: a[0],
        "cat": lambda a, b: Tensor.cat([a, b]),
        "stack": lambda a, b: Tensor.stack([a, b]),
        "stack_padded": lambda a, b: Tensor.stack_padded([a, b], [3], 0.0),
        "pad_sequence": lambda a, b: Tensor.pad_sequence([a, b], return_lengths=True),
        "tensordot_axes": lambda a, b: a.tensordot(b, 1),
        "tensordot": lambda a, b: a.tensordot(b, ([1], [0])),
        "einsum": lambda a, b: Tensor.einsum("ij,jk->ik", [a, b]),
        "symmetric_matmul_with_side": la.symmetric_matmul,
        "triangular_matmul_with_options": la.triangular_matmul,
        "advanced_index": lambda a: a[idx],
        "copy_many_to": lambda a, b: Tensor.copy_many_to([a, b], "cpu"),
        "matrix_power": lambda a: la.matrix_power(a, 3),
        "sparse_solve": lambda a, b: la.sparse_solve(
            a, idx, Tensor([0, 1, 2], dtype="int64"), b
        ),
        "solve_with_options": la.solve,
        "triangular_solve_with_options": la.triangular_solve,
    }
    return overrides.get(name, getattr(la, name, f))(*xs)


def _flat(result):
    return [result] if isinstance(result, Tensor) else list(result)


@pytest.mark.parametrize(
    "name,callback,specs", [(n, *v) for n, v in _migration_cases().items()]
)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_eager_to_ir_migration(name, callback, specs, dtype):
    """Compare values, finite-difference JVPs and the VJP adjoint identity."""

    def tensor(s, j):
        a = (
            np.arange(np.prod(s.shape), dtype="float64").reshape(s.shape) * 0.17
            + 0.32
            + 0.04 * j
        )
        if s.shape == (2, 2):
            a = np.array([[3.0, 0.4], [0.4, 1.7]])
        if s.dtype == "uint8":
            a = np.array([1, 0], dtype="uint8")
        if name == "acosh":
            a += 1
        return Tensor(a, dtype=s.dtype)

    specs = [TensorSpec(s.shape, dtype) if s.dtype == "float64" else s for s in specs]
    xs = [tensor(s, i) for i, s in enumerate(specs)]
    rng = np.random.default_rng(36)
    p = make_ir(callback, *specs)
    y = _flat(_eager_reference(name, callback, xs))
    tol = 1e-5 if dtype == "float32" else 1e-10
    for run in (p, p.freeze(cse=True)):
        for a, b in zip(y, _flat(run(*xs)), strict=True):
            assert a.dtype == b.dtype
            np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=tol, atol=tol)
    ds = [
        Tensor(rng.standard_normal(s.shape), dtype=s.dtype)
        for s in specs
        if s.dtype == dtype
    ]
    vs = [
        Tensor(rng.standard_normal(t.shape), dtype=t.dtype)
        for t in y
        if t.dtype in ("float32", "float64")
    ]
    dy = p.jvp_compact()(*xs, *ds)[len(y) :]
    dx = p.vjp_compact()(*xs, *vs)

    def dot(a, b):
        return sum(np.vdot(x.numpy(), y.numpy()) for x, y in zip(a, b, strict=True))

    tol = 1e-4 if dtype == "float32" else 1e-7
    np.testing.assert_allclose(dot(dy, vs), dot(dx, ds), atol=tol, rtol=tol)
    if dtype == "float32":
        return  # Use double precision for the independent finite differences.
    h = 1e-5

    def shift(t):
        it = iter(ds)
        return [
            Tensor(x.numpy() + t * next(it).numpy()) if x.dtype == "float64" else x
            for x in xs
        ]

    lo, hi = [_flat(_eager_reference(name, callback, shift(t))) for t in [-h, h]]
    diffs = [
        (b.numpy() - a.numpy()) / (2 * h)
        for a, b in zip(lo, hi, strict=True)
        if a.dtype == "float64"
    ]
    for x, d in zip(diffs, dy, strict=True):
        np.testing.assert_allclose(x, d.numpy(), rtol=1e-4, atol=1e-6)
