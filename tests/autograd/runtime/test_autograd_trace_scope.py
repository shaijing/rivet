"""Nested trace ownership, unwinding and reverse reentry."""

import pytest

from rivet import Tensor
from rivet.autograd import AutogradError, grad, is_grad_enabled, no_grad, vjp


def rejected(f):
    with pytest.raises(AutogradError) as exc:
        f()
    assert exc.value.kind == "HigherOrderUnsupported"


def test_exception_closes_only_the_child_and_siblings_cannot_reuse_it():
    x = Tensor(3.0)

    def objective(outer):
        parent = outer.graph().nodes[0].layer
        assert parent != 0
        escaped = []

        def interrupt(child):
            escaped.append(child)
            with no_grad():
                raise LookupError("interrupted trace")

        with pytest.raises(LookupError, match="interrupted trace"):
            vjp(interrupt, outer)
        assert is_grad_enabled()
        old = escaped[0]
        previous = old.graph().nodes[0]
        assert previous.parent_layer == parent

        def reuse(sibling):
            current = sibling.graph().nodes[0]
            assert current.parent_layer == parent
            assert current.layer != previous.layer
            return old

        rejected(lambda: vjp(reuse, outer))
        rejected(lambda: vjp(Tensor.square, old))
        captured = grad(lambda z: z * outer)(outer)
        return captured + outer.square()

    with no_grad():
        assert grad(objective)(x).item() == 7
        assert not is_grad_enabled()
    assert is_grad_enabled()
    assert grad(Tensor.square)(x).item() == 6


def test_failed_reverse_reentry_keeps_the_guard_live_until_return():
    x = Tensor(3.0).require_grad()
    y = x.square()

    def reenter(g):
        rejected(lambda: grad(Tensor.square)(g))
        rejected(lambda: g.detach().require_grad().backward())
        return grad(Tensor.square)(g)

    hook = x.register_hook(reenter)
    rejected(y.backward)
    assert x.grad is None
    assert hook.remove()
    assert grad(Tensor.square)(x).item() == 6
    y.backward()
    assert x.grad.item() == 6


def test_disabled_recording_does_not_keep_captured_storage():
    x = Tensor(3.0).require_grad()
    coefficient = Tensor(2.0)
    with no_grad():
        result = x * coefficient
    assert not result.requires_grad and coefficient.is_uniquely_owned()
    assert result.item() == 6
    tracked = x * coefficient
    assert tracked.requires_grad and not coefficient.is_uniquely_owned()
    del tracked
    assert coefficient.is_uniquely_owned()
