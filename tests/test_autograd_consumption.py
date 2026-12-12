"""Default backward consumes one root only after a successful commit."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from rivet import Tensor
from rivet.autograd import AutogradError, backward_many, vjp


def consumed(fn):
    with pytest.raises(AutogradError) as err:
        fn()
    assert err.value.kind == "Consumed"


def test_root_lifetime_is_separate_from_leaf_accumulation():
    x = Tensor(2.0).require_grad()
    z = x.square()
    y = z * x
    alias = y
    sibling = z + x
    _, pull = vjp(lambda a: a**3, x)
    y.backward()
    consumed(alias.backward)
    consumed(lambda: y.backward(retain_graph=True))
    assert x.grad.item() == 12
    sibling.backward()
    z.backward()
    assert x.grad.item() == 21
    assert pull.apply_scalar().item() == pull.apply(Tensor(1.0)).item() == 12
    snapshot = x.grad
    x.zero_grad()
    consumed(y.backward)
    assert x.grad is None and snapshot.item() == 21
    (x.square() * x).backward()
    assert x.grad.item() == 12


def test_consumed_last_root_and_invalid_seed_both_allow_retry():
    x = Tensor(2.0).require_grad()
    a = x.square()
    b = x * 3
    b.backward()
    consumed(lambda: backward_many((a, b)))
    assert x.grad.item() == 3
    c = x + x
    roots = a, c, a
    with pytest.raises(AutogradError) as exc:
        backward_many(roots, (None, None, Tensor([1.0])))
    assert exc.value.kind == "SeedMismatch" and x.grad.item() == 3
    backward_many(roots)
    assert x.grad.item() == 13
    consumed(a.backward)
    consumed(c.backward)


def test_losing_concurrent_caller_never_commits():
    x = Tensor(3.0).require_grad()
    y = x.square()
    gate = Barrier(2, timeout=10)

    def observe(g):
        gate.wait()
        gate.wait()

    y.register_hook(observe)
    with ThreadPoolExecutor(1) as pool:
        task = pool.submit(y.backward)
        gate.wait()
        try:
            with pytest.raises(AutogradError) as exc:
                y.backward()
            assert exc.value.kind == "BackwardInProgress"
        finally:
            gate.wait()
        task.result()
    consumed(y.backward)
    assert x.grad.item() == 6
