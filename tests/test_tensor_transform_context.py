from concurrent.futures import ThreadPoolExecutor

import pytest

from rivet import Tensor, TransformContext, TransformFrame


def test_nested_invocations_restore_parent_and_return_result():
    ctx = TransformContext
    assert ctx.current() is None
    assert ctx.with_parent(ctx.depth) == 0

    def outer():
        first = ctx.current()
        assert isinstance(first, TransformFrame)
        assert first.kind == "jvp"
        assert ctx.depth() == 1

        def inner():
            second = ctx.current()
            assert second.kind == "jvp"
            assert second.id != first.id
            assert ctx.depth() == 2
            assert ctx.with_parent(ctx.current) == first
            assert ctx.current() == second
            return Tensor.ones((2,)).square()

        result = ctx.scope("jvp", inner)
        assert ctx.current() == first
        return result

    assert ctx.scope("jvp", outer).numpy().tolist() == [1, 1]
    assert ctx.current() is None


def test_exceptions_restore_scopes():
    ctx = TransformContext

    def fail():
        assert ctx.current() is None
        raise RuntimeError("callback error")

    def outer():
        frame = ctx.current()
        with pytest.raises(RuntimeError, match="callback error"):
            ctx.with_parent(fail)
        with pytest.raises(ValueError, match="jvp"):
            ctx.scope("invalid", fail)
        assert ctx.current() == frame
        raise LookupError("outer error")

    with pytest.raises(LookupError, match="outer error"):
        ctx.scope("vjp", outer)
    assert ctx.depth() == 0


def test_transform_frames_are_thread_local():
    ctx = TransformContext

    def worker():
        assert ctx.current() is None
        return ctx.scope("vmap", ctx.current)

    def outer():
        frame = ctx.current()
        with ThreadPoolExecutor(max_workers=1) as pool:
            other = pool.submit(worker).result()
        assert other.kind == frame.kind == "vmap"
        assert other.id != frame.id
        assert ctx.current() == frame

    ctx.scope("vmap", outer)
