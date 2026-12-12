"""Versioned IR decompositions and executable capability checks."""

import gc
import weakref

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import (
    Primitive,
    PrimitiveCapability,
    PrimitiveId,
    PrimitiveRegistry,
    TensorSpec,
    make_ir,
    register_pytree_node,
    unregister_pytree_node,
)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_builtin_probes_check_real_attributes_and_transform_restrictions(dtype):
    r = PrimitiveRegistry()
    x = Tensor([2, 3], dtype=dtype)
    spec = TensorSpec.of(x)
    op = Primitive("sum", axes=[0])
    result = r.query(op, [spec])
    assert isinstance(result, PrimitiveCapability)
    assert result.supported and result.restriction is None
    assert (result.name, result.version, result.transform) == ("sum", 1, "execute")
    assert result.outputs == [TensorSpec.of(op.execute(x))]
    for bad, arg in [
        (Primitive("sum", axes=[1]), x),
        (op, Tensor([2, 3], dtype="int64")),
    ]:
        answer = r.query(bad, [TensorSpec.of(arg)])
        assert not answer.supported and answer.restriction and not answer.outputs
        with pytest.raises(ValueError):
            bad.execute(arg)
    bad_grad = r.query(Primitive("neg"), [spec], "grad")
    assert not bad_grad.supported and bad_grad.restriction
    assert bad_grad.outputs == [spec]
    with pytest.raises(ValueError):
        make_ir(lambda t: -t, spec).grad()
    with pytest.raises(ValueError, match="unknown primitive transform"):
        r.query(op, [spec], "mystery")


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_extension_replay_and_capabilities_match_execution(dtype):
    r = PrimitiveRegistry()
    x = Tensor([2, 3], dtype=dtype)
    seed = Tensor(2, dtype=dtype)
    spec = TensorSpec.of(x)
    rule = make_ir(lambda t: (t.square() + t).sum(), spec)
    key = r.register("quadratic", 1, rule)
    assert isinstance(key, PrimitiveId)
    assert (key.name, key.version) == ("quadratic", 1)
    for transform in (
        "infer",
        "execute",
        "linearize",
        "jvp",
        "vjp",
        "grad",
        "vmap",
        "compile",
    ):
        answer = r.query(key, (spec,), transform)
        assert answer.supported, answer.restriction
        assert answer.outputs == [TensorSpec.of(seed)]
    p = make_ir(lambda t: r.resolve(key)(t), spec)
    y, linear = p.linearize()(x)
    assert y.item() == 18 and linear(x.ones_like()).item() == 12
    np.testing.assert_array_equal(linear.transpose()(seed)[0].numpy(), [10, 14])
    assert p.jvp()(x, x.ones_like())[1].item() == 12
    np.testing.assert_array_equal(p.vjp()(x, seed)[0].numpy(), [10, 14])
    np.testing.assert_array_equal(p.grad()(x)[0].numpy(), [5, 7])
    batch = Tensor([[2, 3], [0, 1]], dtype=dtype)
    np.testing.assert_array_equal(p.vmap(2)(batch).numpy(), [18, 2])
    assert p.compile()(x).item() == 18


def test_version_is_checked_before_shape_and_replay_preserves_pytrees():
    r = PrimitiveRegistry()
    spec = TensorSpec(())
    rule = make_ir(lambda d: {"pair": (d["a"], d["a"].square())}, {"a": spec})
    key = r.register("pair", 1, rule)
    x = Tensor(3.0)
    old = make_ir(lambda t: r.resolve(key)({"a": t})["pair"][1], spec)
    assert not r.query(key, [TensorSpec((2,))]).supported
    assert r.query(key, [spec]).outputs == [spec, spec]
    foreign = PrimitiveRegistry().register("pair", 1, rule)
    assert foreign.identity != key.identity
    with pytest.raises(ValueError, match="identity"):
        r.resolve(foreign)
    with pytest.raises(ValueError, match="version"):
        r.register("pair", 1, rule)
    assert r.resolve(key)({"a": x})["pair"][1].item() == 9
    new = r.register("pair", 2, make_ir(lambda t: t + t, spec))
    assert new.identity == key.identity and new.version == 2
    with pytest.raises(ValueError, match="stale"):
        r.query(key, [])
    with pytest.raises(ValueError, match="stale"):
        r.resolve(key)
    assert old(x).item() == 9 and r.resolve(new)(x).item() == 6


def test_registry_releases_tree_metadata_cycles():
    class Box:
        def __init__(self, value, meta):
            self.value = value
            self.meta = meta

    class Codec:
        def join(self, meta, items):
            return Box(items[0], meta)

    codec = Codec()
    register_pytree_node(Box, lambda box: ((box.value,), box.meta), codec.join)
    try:
        codec.registry = PrimitiveRegistry()
        ref = weakref.ref(codec)
        codec.registry.register(
            "cycle", 1, make_ir(lambda b: b.value, Box(Tensor(2.0), "tag"))
        )
        del codec
    finally:
        unregister_pytree_node(Box)
    gc.collect()
    assert ref() is None


def test_activity_is_structural_and_separate_from_rule_support():
    r = PrimitiveRegistry()
    specs = [TensorSpec(())] * 3
    p = make_ir(lambda x, y, unused: ((x + y).stop_gradient(), x.square()), *specs)
    key = r.register("pair", 1, p)
    answer = r.query(key, specs, "grad")
    assert answer.input_tangents == ["active", "zero", "unused"]
    assert not answer.supported and answer.restriction
    integer = TensorSpec((2,), dtype="int64")
    unsupported = r.query(Primitive("neg"), [integer], "jvp")
    assert unsupported.input_tangents == ["no_tangent"]
    assert not unsupported.supported and unsupported.restriction
