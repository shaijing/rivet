"""Gradient observation, failure atomicity and forward-site diagnostics."""

import gc
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import (
    AutogradError,
    backward_many,
    detect_anomaly,
    grad,
    gradients,
    vjp,
)


def test_finalized_hooks_order_removal_and_retained_snapshots():
    x = Tensor(2.0).require_grad()
    z = x.square()
    z.retain_grad()
    z.retain_grad()
    log = []
    observe = z.register_hook(lambda g: log.append(g.item()))
    replace = z.register_hook(lambda g: g * 3.0)
    after = z.register_hook(lambda g: log.append(g.item()))
    loss = z * z
    roots = (loss, z, loss)
    backward_many(roots, retain_graph=True)
    assert log == [17, 51]
    old = z.grad
    assert old.item() == 51 and x.grad.item() == 204
    assert replace.remove() and not replace.remove()
    dz, dx = gradients(roots, (z, x))
    assert dz.item() == 17 and dx.item() == 68
    assert old.item() == z.grad.item() == 51
    assert log == [17, 51, 17, 17]
    assert observe.remove() and after.remove()
    backward_many(roots)
    assert old.item() == 51 and z.grad.item() == 68 and x.grad.item() == 272
    z.zero_grad()
    assert z.grad is None and old.item() == 51


def test_failed_hooks_and_reentrancy_preserve_all_slots():
    a, b = Tensor(2.0).require_grad(), Tensor(3.0).require_grad()
    z = a * b
    z.retain_grad()
    z.backward(retain_graph=True)

    def fail(_):
        raise LookupError("hook exception")

    for fn, exc in [
        (fail, LookupError),
        (lambda g: "bad", TypeError),
        (lambda g: Tensor([0.0]), AutogradError),
        (lambda g: Tensor(0.0, dtype="float32"), AutogradError),
        (lambda g: z.backward(), AutogradError),
    ]:
        handle = a.register_hook(fn)
        with pytest.raises(exc):
            backward_many((z, b))
        assert [v.grad.item() for v in (a, b, z)] == [3.0, 2.0, 1.0]
        assert handle.remove()
    z.backward()
    assert [v.grad.item() for v in (a, b, z)] == [6.0, 4.0, 2.0]


def test_removal_during_hook_and_concurrent_queries():
    x = Tensor(3.0).require_grad()
    y = x.square()
    y.retain_grad()

    def once(g):
        assert handle.remove()
        return g * 2.0

    handle = y.register_hook(once)
    assert y.gradients().get(x).item() == 12
    assert y.gradients().get(x).item() == 6
    observer = y.register_hook(lambda g: g * 3.0)
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda _: y.backward(retain_graph=True), range(48)))
    assert x.grad.item() == 48 * 18 and y.grad.item() == 48 * 3
    assert observer.remove()


def test_hook_receives_strided_seed_and_graph_is_released():
    class Observer:
        def __call__(self, g):
            np.testing.assert_array_equal(g.numpy(), [[1.0, 3.0], [2.0, 4.0]])

    x = Tensor.ones((2, 2), dtype="float64").require_grad()
    callback = Observer()
    ref = weakref.ref(callback)
    handle = x.register_hook(callback)
    del callback
    x.backward(Tensor([[1.0, 2.0], [3.0, 4.0]]).t())
    assert ref() is not None
    del x
    gc.collect()
    assert ref() is None and not handle.remove()
    with pytest.raises(AutogradError):
        Tensor(1.0).retain_grad()
    with pytest.raises(AutogradError):
        Tensor(1.0).register_hook(lambda g: g)


def test_transform_hooks_on_cached_plan_are_live():
    handles = []

    def model(x):
        handles.append(x.register_hook(lambda g: g * 2.0))
        return x.square().sum()

    _, pb = vjp(model, Tensor([1.0, 2.0]))
    np.testing.assert_array_equal(pb.apply_scalar().numpy(), [4.0, 8.0])
    assert handles[0].remove()
    np.testing.assert_array_equal(pb.apply_scalar().numpy(), [2.0, 4.0])
    assert grad(lambda t: grad(lambda a: a.square())(t))(Tensor(2.0)).item() == 2.0


@pytest.mark.parametrize("op", ["log", "sqrt"])
def test_anomaly_site_and_nesting(op):
    x = Tensor([0.0, 1.0]).require_grad()
    with detect_anomaly():
        y = getattr(x, op)().sum()
        with detect_anomaly(check_inf=False):
            assert np.isinf(y.gradients().get(x).numpy()[0])
        with pytest.raises(AutogradError) as exc:
            y.backward()
    err = exc.value
    assert err.kind == "Anomaly" and err.op == op and err.dtype == "float64"
    for token in (
        "Inf",
        "TensorId",
        "shape",
        "[2]",
        "test_autograd_debug.py",
        "test_anomaly_site_and_nesting",
    ):
        assert token in err.reason
    assert x.grad is None
    with pytest.raises(AutogradError):
        y.backward()
    getattr(x, op)().sum().backward()
    assert np.isinf(x.grad.numpy()[0])


def test_anomaly_nan_from_hook_and_nonfinite_seed_are_atomic():
    x = Tensor(2.0).require_grad()
    x.backward()
    with detect_anomaly():
        handle = x.register_hook(lambda g: g * float("nan"))
        with pytest.raises(AutogradError, match="NaN in hook"):
            x.square().backward()
        handle.remove()
        with pytest.raises(AutogradError, match="Inf in seed"):
            x.square().backward(Tensor(float("inf")))
        assert x.grad.item() == 1
    x.square().backward()
    assert x.grad.item() == 5


def test_anomaly_in_persistent_add_rolls_back_every_leaf():
    a, b = Tensor(1.0).require_grad(), Tensor(2.0).require_grad()
    max_seed = Tensor(float(np.finfo(np.float64).max))
    b.backward(max_seed, retain_graph=True)
    with (
        pytest.raises(AutogradError, match="persistent accumulation"),
        detect_anomaly(),
    ):
        backward_many([a, b], [Tensor(1.0), max_seed])
    assert a.grad is None and b.grad.item() == max_seed.item()


def test_query_stops_at_target_without_calling_custom_parent():
    from rivet.autograd import custom_vjp

    @custom_vjp
    def scale(t):
        return t * 2

    def fail(saved, seed):
        raise LookupError("unreachable derivative")

    scale.defvjp(lambda t: (scale(t), None), fail)
    x = Tensor(3.0).require_grad()
    z = scale(x)
    assert gradients(z.square(), z)[0].item() == 12.0
    with pytest.raises(LookupError):
        gradients(z.square(), x)
