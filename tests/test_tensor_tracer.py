import numpy as np
import pytest

from rivet import ExclusiveTensor, Generator, Primitive, Tensor, TransformContext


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
