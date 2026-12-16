"""Every registered spelling and arity needs a representative signature."""

from pathlib import Path

import pytest

from rivet import RandomKey, Tensor
from rivet.autograd import (
    BackendRegistry,
    Primitive,
    PrimitiveDefinition,
    PrimitiveRegistry,
    TensorSpec,
    checkpoint,
    cond,
    fori_loop,
    make_ir,
    scan,
    switch,
    while_loop,
)


def region_examples():
    s = TensorSpec(())
    base = make_ir(lambda t: t.square(), s)
    rule = make_ir(lambda t, d: 2 * t * d, s, s)
    rev = base.custom_vjp(rule)
    programs = [
        base.custom_jvp(rule),
        rev,
        rev.grad(),
        make_ir(lambda t: checkpoint(lambda a: a.square(), t), s),
        make_ir(lambda t: cond(t, lambda a: a, lambda a: a.square(), t), s),
        make_ir(lambda t: switch(t, [lambda a: a, lambda a: a.square()], t), s),
        make_ir(lambda t: fori_loop(0, 3, lambda i, c: 2 * c, t), s),
        make_ir(
            lambda t: while_loop(
                lambda a: a.lt_scalar(4), lambda a: 2 * a, t, max_steps=3
            ),
            s,
        ),
        make_ir(
            lambda t, x: scan(lambda a, y: (a + y, a * y), t, x), s, TensorSpec((2,))
        ),
    ]
    examples = {}
    for p in programs:
        for op, args, _ in p.instructions:
            examples[op.name] = op, [p.values[i].spec for i in args]
    return examples


def example(row, regions):
    name = row.name
    if row.arity is None or name == "checkpoint":
        return regions[name]
    if name == "device_copy":
        return Primitive(name, value="cpu"), [TensorSpec((2,))]
    if name in ("factor", "factor_jvp", "factor_vjp"):
        return Primitive(name, value="inverse"), [TensorSpec((2, 2))] * row.arity
    spec = TensorSpec((2,))
    opts = {
        "scalar": {"value": 2.0},
        "constant": {"value": Tensor(2.0)},
        "cast": {"dtype": "float32"},
        "sum": {"axes": [0]},
        "mean": {"axes": [0]},
        "min": {"axes": [0]},
        "max": {"axes": [0]},
        "broadcast": {"shape": (2, 2)},
        "reshape": {"shape": (1, 2)},
        "permute": {"axes": [0]},
        "powf": {"exponent": 3.0},
        "polygamma": {"order": 1},
        "bessel_jn": {"order": 1},
        "bessel_yn": {"order": 1},
        "betainc": {"a": 2.0, "b": 3.0},
        "beta_density": {"a": 2.0, "b": 3.0},
        "zeta": {"s": 2.0},
    }
    if name.startswith("random_"):
        opts[name] = {"key": RandomKey(22), "shape": (2,)}
    if name in ("gather", "index_select", "scatter_add", "index_add"):
        opts[name] = {"shape": (2,), "dim": 0, "indexes": Tensor([0, 1], dtype="int64")}
        if name.endswith("_add"):
            opts[name]["zero_base"] = row.arity == 1
    return Primitive(name, **opts.get(name, {})), [spec] * row.arity


def test_catalogue_probes_match_declarations():
    r = PrimitiveRegistry()
    rows = r.capability_matrix()
    assert len({(row.name, row.arity) for row in rows}) == len(rows)
    regions = region_examples()
    errors = []
    for row in rows:
        op, specs = example(row, regions)
        assert op.rule.name == op.name == row.name
        assert op.arity == len(specs)
        d = r.definition(op, specs)
        assert d.version == row.version
        assert len(d.abstract_eval()) == len(d.program.outputs)
        assert d.name == row.name
        assert d.program.freeze().instruction_count == 1
        assert row.partial_eval != "Fold" or row.effects == "Pure"
        for answer in d.matrix():
            expected = row.restriction(answer.transform)
            if answer.transform == "grad" and (
                len(answer.outputs) != 1 or answer.outputs[0].shape != ()
            ):
                expected = "requires a scalar result"
            if answer.supported != (expected is None):
                errors.append(
                    (
                        row.name,
                        row.arity,
                        answer.transform,
                        expected,
                        answer.restriction,
                    )
                )
    assert not errors, errors


def test_generated_matrix_is_current():
    path = Path(__file__).resolve().parents[3] / "docs/autograd/primitive-rules.md"
    assert path.read_text() == PrimitiveRegistry().matrix_markdown()


def test_definition_is_executable_and_keeps_custom_rules_and_tree():
    r = PrimitiveRegistry()
    x = Tensor(2.0)
    body = make_ir(lambda a: {"out": a.square()}, x)
    derivative = make_ir(lambda a, d: 3 * a * d, x, x)
    definition = PrimitiveDefinition("square", 1, body).with_jvp(derivative)
    key = r.register_primitive(definition)
    d = r.definition(key, [TensorSpec.of(x)])
    assert d.id == key == r.get(key).id
    assert d(x)["out"].item() == 4
    assert make_ir(lambda a: d(a)["out"], x).grad()(x)[0].item() == 6
    assert d.program.jvp()(x, Tensor(1.0))[1]["out"].item() == 6
    assert d.query("jet").supported
    assert d.effects == []
    assert d.vmap(2)(Tensor([1.0, 2.0]))["out"].numpy().tolist() == [1, 4]
    assert d.linearize()(x)[1](Tensor(1.0))["out"].item() == 6
    assert d.partial_eval([False]).run(x)["out"].item() == 4
    assert r.query(key, [TensorSpec.of(x)], "partial_eval").supported
    with pytest.raises(ValueError, match="version"):
        r.register_primitive(definition)
    new = r.register_primitive(PrimitiveDefinition("square", 2, body))
    with pytest.raises(ValueError, match="stale"):
        r.get(key)
    assert r.get(new).program.jvp()(x, Tensor(1.0))[1]["out"].item() == 4
    assert d.program.jvp()(x, Tensor(1.0))[1]["out"].item() == 6


def test_backend_lowering_is_local_and_checked_before_caching():
    r = PrimitiveRegistry()
    backends = BackendRegistry()
    x = Tensor(3.0)
    s = TensorSpec.of(x)
    body = make_ir(lambda a: a + a, x)
    alt = make_ir(lambda a: a * 2, x)
    d = r.get(r.register("twice", 1, body))
    before = backends.compile_primitive("interpreter", d)
    with pytest.raises(ValueError, match="signature"):
        backends.register_lowering("interpreter", d, make_ir(lambda a: (a, a), x))
    with pytest.raises(ValueError, match="effects"):
        backends.register_lowering(
            "interpreter", d, make_ir(lambda a: a.random_uniform(RandomKey(7)), x)
        )
    backends.register_lowering("interpreter", d, alt)
    with pytest.raises(ValueError, match="duplicate"):
        backends.register_lowering("interpreter", d, alt)
    after = backends.compile_primitive("interpreter", d)
    assert after.fingerprint != before.fingerprint
    assert before(x).item() == after(x).item() == 6
    assert backends.lower("native", d).fingerprint == before.fingerprint
    assert backends.cache_size == 2
    new = r.get(r.register("twice", 2, body))
    assert backends.lower("interpreter", new).fingerprint == before.fingerprint
    other = r.definition(Primitive("add"), [s, s])
    assert backends.compile_primitive("native", other)(x, x).item() == 6


def test_declaration_coverage_and_descriptions_share_probe_order():
    registry = PrimitiveRegistry()
    descriptions = registry.transform_descriptions()
    assert all(descriptions.values())
    assert "compile" in descriptions
    automatic = [name for name in descriptions if name != "compile"]
    for rule in registry.capability_matrix():
        assert list(rule.coverage()) == automatic
        assert rule.coverage() == {t: rule.restriction(t) for t in automatic}
        assert rule.algorithm("infer") == rule.abstract_eval
        assert rule.algorithm("linearize") == rule.linearize
        assert rule.algorithm("jvp") == rule.jvp
        assert rule.algorithm("vmap") == rule.batching
        assert rule.algorithm("jet") == rule.jet
        assert rule.algorithm("partial_eval") == rule.partial_eval
        assert rule.algorithm("effects") == rule.effects
        assert rule.algorithm("native") == rule.native
        assert rule.algorithm("cuda") == rule.cuda
        assert rule.algorithm("execute") is None
    assert Primitive("mul").rule.jvp == "Bilinear"
    with pytest.raises(ValueError):
        Primitive("mul").rule.algorithm("unknown")
    for row in registry.operation_catalog("float16"):
        assert list(row.coverage()) == automatic
        assert row.coverage() == {t: row.restriction(t) for t in automatic}
