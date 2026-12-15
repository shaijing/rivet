"""Cross-check the public catalogue against the compiler and device APIs."""

from pathlib import Path

import pytest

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


def test_registered_dependencies_cover_real_decompositions():
    x = TensorSpec((2,))
    examples = {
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
