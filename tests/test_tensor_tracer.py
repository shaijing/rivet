import numpy as np
import pytest

from rivet import (
    ExclusiveTensor,
    Generator,
    Primitive,
    Tensor,
    TransformContext,
    jet,
    jvp,
)


def test_tracer_preserves_view_and_metadata():
    x = Tensor.arange(8, dtype="float32").reshape((2, 4)).t()[1:3]
    assert not x.is_tracer
    assert x.trace_frame is None
    with pytest.raises(RuntimeError, match="active transform scope"):
        x.as_tracer()

    def run():
        t = x.as_tracer()
        assert t.is_tracer
        assert t.trace_frame == TransformContext.current()
        assert t.spec() == x.spec()
        assert t.strides == x.strides
        assert t.storage_offset == x.storage_offset
        assert t.same_storage(x)
        assert Primitive("square").infer([t]) == Primitive("square").infer([x])
        assert "Tracer" in repr(t)
        return t.as_tracer().primal()

    result = TransformContext.scope("jvp", run)
    assert not result.is_tracer
    np.testing.assert_array_equal(result.numpy(), x.numpy())


def test_nested_and_escaped_tracers():
    x = Tensor.ones((2,))

    def outer():
        t = x.as_tracer()

        def inner():
            wrapped = t.as_tracer()
            assert wrapped.trace_frame != t.trace_frame
            assert wrapped.primal().trace_frame == t.trace_frame
            assert TransformContext.with_parent(t.primal).same_storage(x)
            return wrapped

        escaped = TransformContext.scope("jvp", inner)
        with pytest.raises(RuntimeError, match="inactive transform"):
            escaped.primal()
        return t

    escaped = TransformContext.scope("jvp", outer)
    assert escaped.spec() == x.spec()
    with pytest.raises(RuntimeError, match="inactive transform"):
        escaped.square()
    with pytest.raises(RuntimeError, match="inactive transform"):
        TransformContext.scope("jvp", escaped.as_tracer)


def test_tracer_rejects_exports_kernels_and_stateful_operations():
    x = Tensor.ones((2,))
    rng = Generator(42)
    dest = ExclusiveTensor(x)

    def run():
        t = x.as_tracer()
        state = rng.state
        for operation in (
            t.numpy,
            t.__dlpack__,
            t.square,
            lambda: x.mul(t),
            lambda: Tensor.stack([x, t]),
            lambda: t.rand_like(generator=rng),
            lambda: dest.axpy(t, alpha=3),
            lambda: ExclusiveTensor(t),
        ):
            with pytest.raises((RuntimeError, ValueError), match="unresolved tracer"):
                operation()
        assert state == rng.state

    TransformContext.scope("vmap", run)
    np.testing.assert_array_equal(dest.into_tensor().numpy(), x.numpy())


def test_abstract_input_has_spec_without_layout_or_data():
    spec = {"shape": (8192, 8192), "dtype": "float32", "device": "cpu"}
    with pytest.raises(RuntimeError, match="active transform"):
        Tensor.abstract_tracer(spec)
    with pytest.raises(ValueError, match="IR scope"):
        TransformContext.scope("jvp", lambda: Tensor.abstract_tracer(spec))

    def trace():
        x = Tensor.abstract_tracer(spec)
        assert x.is_abstract and x.is_tracer and x.trace_frame.kind == "ir"
        assert x.ir_value_id == 0
        assert x.as_tracer().ir_value_id == 0
        assert x.spec() == spec
        assert x.logical_bytes == 256 * 1024**2 and x.storage_bytes == 0
        assert not x.same_storage(x) and not x.is_contiguous()
        assert Primitive("square").abstract_eval([x]) == Primitive(
            "square"
        ).abstract_eval([spec])
        for operation in (
            x.primal,
            lambda: x.strides,
            lambda: x.storage_offset,
            x.storage_bounds,
            lambda: x.validate_for_storage(0),
        ):
            with pytest.raises(RuntimeError, match="abstract tracer"):
                operation()
        for operation in (x.numpy, x.__dlpack__, x.square, lambda: ExclusiveTensor(x)):
            with pytest.raises((RuntimeError, ValueError), match="unresolved tracer"):
                operation()

        def wrap():
            t = x.as_tracer()
            assert t.is_abstract and t.ir_value_id is None
            assert t.primal().ir_value_id == 0
            with pytest.raises(RuntimeError, match="abstract tracer"):
                _ = t.strides

        TransformContext.scope("vmap", wrap)
        assert Tensor.abstract_tracer(((), "float64")).ir_value_id == 1
        assert Tensor.abstract_tracer(((0, 3), "float32")).size == 0
        return x

    escaped = TransformContext.scope("ir", trace)
    assert escaped.spec() == spec
    for operation in (escaped.primal, escaped.square, lambda: escaped.strides):
        with pytest.raises(RuntimeError, match="inactive transform"):
            operation()


def test_ad_layers_preserve_abstract_outer_input():
    def run():
        x = Tensor.abstract_tracer(((3,), "float32"))
        direction = Tensor.ones((3,))

        def identity(t):
            assert t.is_abstract and t.primal().ir_value_id == x.ir_value_id
            assert t.primal().trace_frame == x.trace_frame
            with pytest.raises(RuntimeError, match="abstract tracer"):
                _ = t.strides
            return t

        primal, tangent = jvp(identity, x, direction)
        assert primal.ir_value_id == x.ir_value_id
        assert tangent.same_storage(direction)
        primal, terms = jet(identity, x, [direction])
        assert primal.ir_value_id == x.ir_value_id
        assert terms[0].same_storage(direction)
        with pytest.raises(RuntimeError, match="abstract tracer"):
            jvp(lambda t: t.floor(), x, direction)

    TransformContext.scope("ir", run)
