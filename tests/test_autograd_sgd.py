"""Functional updates leave inputs and their gradient slots intact."""

from collections import OrderedDict

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import grad, no_grad, sgd_step


def test_tree_update_preserves_metadata_and_occurrences():
    x = Tensor([1.0, 2.0], dtype="float32").require_grad()
    x.sum().backward()
    p = OrderedDict(pair=[x, x], static=("train", 4))
    g = OrderedDict(pair=[x, x * 2], static=(None, None))
    lr = Tensor(0.25, dtype="float64")
    updated, state = sgd_step(p, g, lr)
    assert list(updated) == list(state) == list(p)
    assert updated["static"] == p["static"]
    assert state["static"] == (None, None)
    np.testing.assert_array_equal(updated["pair"][0].detach().numpy(), [0.75, 1.5])
    np.testing.assert_array_equal(updated["pair"][1].detach().numpy(), [0.5, 1])
    assert updated["pair"][0].dtype == "float32"

    def after(rate):
        result, _ = sgd_step(p, g, rate)
        return result["pair"][0].sum() + result["pair"][1].sum()

    hyper = grad(after)(lr)
    assert hyper.item() == -9 and hyper.dtype == lr.dtype
    np.testing.assert_array_equal(x.grad.numpy(), [1, 1])
    np.testing.assert_array_equal(x.detach().numpy(), [1, 2])
    with no_grad():
        assert all(not t.requires_grad for t in sgd_step(x, x, lr))


def test_zero_coefficients_still_carry_derivatives():
    p, g, v = Tensor(2.0), Tensor(3.0), Tensor(5.0)

    def updated(rate, mu, decay):
        param, buf = sgd_step(p, g, rate, velocity=v, momentum=mu, weight_decay=decay)
        return param + buf

    zero = Tensor(0.0)
    actual = grad(updated, (0, 1, 2))(zero, zero, zero)
    assert [t.item() for t in actual] == [-3, 5, 2]


def test_invalid_update_is_atomic():
    x = Tensor([1.0, 2.0]).require_grad()
    x.sum().backward()
    for call in (
        lambda: sgd_step(x, Tensor(1.0), Tensor(0.1)),
        lambda: sgd_step(x, x, x),
        lambda: sgd_step(x, x, Tensor(1, dtype="int32")),
        lambda: sgd_step(x, x, Tensor(0.1), velocity=Tensor(1.0)),
    ):
        with pytest.raises(ValueError, match="sgd_step"):
            call()
    np.testing.assert_array_equal(x.grad.numpy(), [1, 1])
