from types import SimpleNamespace

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import AutogradError, grad, is_grad_enabled, no_grad, value_and_grad


def test_nested_diagnostics_are_detached_without_changing_originals():
    x = Tensor([2.0, -3.0]).require_grad()
    calls = []

    def f(t):
        calls.append(1)
        y = t.square()
        loss = y.sum()
        return loss, {
            "prediction": y,
            "other": [y * 100.0, loss, x],
            "metadata": ("train", True, 1, 2.0, None),
        }

    ((loss, aux), dx) = value_and_grad(f, has_aux=True)(x)
    assert calls == [1]
    assert x.grad is None and x.requires_grad
    assert list(aux) == ["prediction", "other", "metadata"]
    assert aux["metadata"] == ("train", True, 1, 2.0, None)
    np.testing.assert_array_equal(dx.numpy(), [4, -6])
    np.testing.assert_array_equal(aux["prediction"].numpy(), [4, 9])
    np.testing.assert_array_equal(aux["other"][0].numpy(), [400, 900])
    assert loss.same_storage(aux["other"][1]) and loss.item() == 13
    assert x.same_storage(aux["other"][2])
    assert all(not t.requires_grad for t in aux["other"])
    # The only remaining alias of x's storage is the detached result in aux.
    del aux["other"][2]
    assert x.is_uniquely_owned()


def test_aux_with_ordered_positions_and_constant_loss():
    x = Tensor([1.0, 2.0])

    def f(a, b, *, scale):
        return a.sum() * scale, b.square()

    with no_grad():
        (db, da), aux = grad(f, (1, 0), has_aux=True)(x, x, scale=3)
        assert not is_grad_enabled()
    np.testing.assert_array_equal(da.numpy(), [3.0, 3.0])
    np.testing.assert_array_equal(db.numpy(), [0.0, 0.0])
    np.testing.assert_array_equal(aux.numpy(), [1.0, 4.0])
    ((loss, aux), (dx,)) = value_and_grad(
        lambda t: (t.detach().sum(), t.exp()), (0,), has_aux=True
    )(x)
    assert loss.item() == 3 and not aux.requires_grad
    np.testing.assert_array_equal(dx.numpy(), [0.0, 0.0])
    dx, info = grad(lambda t: (t.sum(), None), has_aux=True)(x)
    assert info is None
    np.testing.assert_array_equal(dx.numpy(), [1.0, 1.0])


def test_aux_validation_and_callback_recovery():
    x = Tensor([2.0, 3.0])
    recursive = []
    recursive.append(recursive)
    for f in [
        lambda t: t.sum(),
        lambda t: (t.sum(), 1, 2),
        lambda t: (1, t),
        lambda t: (t.sum(), SimpleNamespace(value=t)),
        lambda t: (t.sum(), {0: t}),
    ]:
        with pytest.raises(TypeError):
            grad(f, has_aux=True)(x)
    with pytest.raises(ValueError, match="acyclic"):
        grad(lambda t: (t.sum(), recursive), has_aux=True)(x)
    with pytest.raises(AutogradError) as exc:
        grad(lambda t: (t, t.sum()), has_aux=True)(x)
    assert exc.value.kind == "SeedMismatch"
    with pytest.raises(TypeError):
        grad(lambda t: t, has_aux=1)
    assert is_grad_enabled()
    assert value_and_grad(lambda t: (t.sum(), "ok"), has_aux=True)(x)[0][1] == "ok"
