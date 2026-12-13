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


def test_registered_dependencies_cover_real_decompositions():
    x = TensorSpec((2,))
    examples = {
        "square": (lambda a: a.square(), [x]),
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
