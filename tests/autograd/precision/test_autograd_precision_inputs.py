"""Functional autocast widens selected inputs and fixes the tangent dtype."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import (
    AutogradError,
    LossScaler,
    MixedPrecision,
    Tangent,
    autocast,
    grad,
    hessian,
    hvp,
    jacfwd,
    jacrev,
    jvp,
    linearize,
    linearize_symbolic,
    value_and_grad,
    vjp,
)

LOW = ("float16", "bfloat16")


def check(tensor, expected):
    assert tensor.dtype == "float32"
    np.testing.assert_array_equal(tensor.numpy(), expected)


def energy(t):
    assert t.dtype == "float32"
    return t.square().sum()


@pytest.mark.parametrize("dtype", LOW)
def test_autocast_promotes_selected_tree_leaves_and_keyword_arguments(dtype):
    x = Tensor([[1, 2], [3, 4]], dtype=dtype).t()
    p = MixedPrecision(dtype)
    promoted = p.promote_input(x)
    check(promoted, [[1, 3], [2, 4]])
    assert promoted.is_contiguous() and not promoted.requires_grad
    with pytest.raises(AutogradError):
        grad(energy)(x)
    with pytest.raises(RuntimeError):
        p.promote_input(Tensor([1], dtype="int64"))
    master = p.master_parameter(x)
    assert p.promote_input(master).same_storage(master)
    p.promote_input(master).sum().backward()
    check(master.grad, np.ones((2, 2)))

    def objective(constant, *, parameters, weight):
        a, b = parameters["pair"]
        assert constant.dtype == dtype and weight.dtype == "float32"
        assert a.dtype == b.dtype == "float32"
        return (a * constant).sum() * weight, b.square()

    with autocast(dtype):
        assert not x.supports_backward("square")
        with pytest.raises(AutogradError):
            x.require_grad()
        weight = Tensor(2.0, dtype=dtype)
        (value, aux), (dw, dp) = value_and_grad(objective, (2, 1), has_aux=True)(
            x, weight=weight, parameters={"pair": (x, x), "tag": True}
        )
        check(value, 60)
        check(aux, [[1, 9], [4, 16]])
        check(dw, 30)
        check(dp["pair"][0], [[2, 6], [4, 8]])
        check(dp["pair"][1], np.zeros((2, 2)))
        assert dp["tag"] is None
        check(grad(lambda t: energy(p.promote_input(t)))(x), [[2, 6], [4, 8]])
        assert grad(Tensor.square)(Tensor(2.0, dtype="float64")).dtype == "float64"
        _, pull = vjp(energy, x)
    check(pull(Tensor(0.5, dtype="float32")), [[1, 3], [2, 4]])
    assert not x.requires_grad and x.grad is None


@pytest.mark.parametrize("dtype", LOW)
def test_f32_direction_and_cotangent_contract_survives_scope_exit(dtype):
    x = Tensor([2, -3], dtype=dtype)
    v = Tensor([1, 2], dtype="float32")
    with autocast(dtype):
        y, dy = jvp(energy, x, v)
        check(y, 13)
        check(dy, -8)
        with pytest.raises(AutogradError) as error:
            jvp(lambda p: energy(p["x"]), {"x": x}, {"x": x})
        assert '["x"]' in str(error.value) and "float32" in str(error.value)
        check(hvp(energy, x, v), [2, 4])
        with pytest.raises(AutogradError):
            hvp(energy, x, x)
        for transform in [jacrev, jacfwd]:
            check(transform(Tensor.square)(x), [[4, 0], [0, -6]])
            check(transform(Tensor.square)(x[:0]), np.empty((0, 0)))
        check(hessian(energy)(x), [[2, 0], [0, 2]])
        with pytest.raises((RuntimeError, ValueError), match="max_bytes"):
            hessian(energy, max_bytes=15)(x)
        check(grad(grad(grad(lambda t: t.square() * t)))(Tensor(2.0, dtype=dtype)), 6)
        _, push = linearize(energy, x)
        _, symbolic = linearize_symbolic(energy, x)
        with autocast(enabled=False), pytest.raises(AutogradError):
            grad(energy)(x)
    assert push.input_specs[0].dtype == "float32"
    check(push(v), -8)
    check(push.verified()(v), -8)
    check(symbolic(v), -8)
    assert symbolic(Tangent.Zero) is Tangent.Zero
    with pytest.raises(AutogradError):
        push(x)


@pytest.mark.parametrize("dtype", LOW)
def test_f32_accumulation_and_loss_scaler_skip_overflow(dtype):
    x = Tensor(1.0, dtype=dtype)
    master = MixedPrecision(dtype).master_parameter(x)
    scaler = LossScaler.dynamic(8.0, growth_interval=1)
    with autocast(dtype):
        scaler.scale(master.broadcast_to((4096,)).sum()).backward()
        scaler.scale(master).backward()
    check(master.grad, 32776)
    assert scaler.step(master.grad, lambda g: check(g[0], 4097))
    assert scaler.get_scale() == 16
    with autocast(dtype):
        g = grad(lambda t: scaler.scale(energy(t)))(Tensor(np.inf, dtype=dtype))
    assert not scaler.step(g, lambda _: pytest.fail("overflow must skip update"))
    assert scaler.get_scale() == 8
    check(master.grad, 32776)
    assert x.grad is None
