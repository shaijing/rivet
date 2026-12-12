import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import AutogradError, grad, no_grad, value_and_grad

CASES = json.loads(
    (
        Path(__file__).resolve().parents[1]
        / "crates/rivet-core/tests/fixtures/autograd_contract.json"
    ).read_text()
)


def test_repeated_formal_parameters_and_slots():
    expected = CASES["arguments"]
    x = Tensor(CASES["x"], dtype="float64").require_grad()
    x.sum().backward()
    calls = 0

    def dot(a, b):
        nonlocal calls
        calls += 1
        assert a.same_storage(b)
        return (a * b).sum()

    evaluate = value_and_grad(dot, argnums=(0, 1))
    with no_grad():
        value, grads = evaluate(x, x)
    assert calls == 1
    assert value.item() == 13 and isinstance(grads, tuple)
    assert [g.numpy().tolist() for g in grads] == expected["same_handle_two_positions"]
    dx = grad(lambda t: dot(t, t))(x)
    assert dx.numpy().tolist() == expected["same_position_used_twice"]
    unused = grad(lambda a, b: dot(a, a), argnums=(1, 0))(x, x)
    assert [g.numpy().tolist() for g in unused] == expected["second_unused_argnums_1_0"]
    np.testing.assert_array_equal(x.grad.numpy(), [1.0, 1.0])


def test_positional_config_and_forwarded_keywords():
    x = Tensor([3.0, -4.0])
    y = Tensor([2.0, 5.0]).require_grad()
    settings = object()

    def loss(a, config, b, *, scale):
        assert config is settings
        return (a * b).sum() * scale

    args = (x, settings, y)
    dx = grad(loss, 0)(*args, scale=2.0)
    assert isinstance(dx, Tensor)
    np.testing.assert_array_equal(dx.numpy(), [4.0, 10.0])
    one = grad(loss, (0,))(*args, scale=2.0)
    assert isinstance(one, tuple) and len(one) == 1
    np.testing.assert_array_equal(one[0].numpy(), dx.numpy())
    evaluate = value_and_grad(loss, (2, 0))
    loss_value, (dy, dx) = evaluate(*args, scale=2.0)
    assert loss_value.item() == -28.0
    np.testing.assert_array_equal(dy.numpy(), [6.0, -8.0])
    np.testing.assert_array_equal(dx.numpy(), [4.0, 10.0])
    assert y.grad is None


def test_validation_before_forward_and_error_recovery():
    x = Tensor([2.0, 3.0])

    def fail(*args):
        pytest.fail("callback should not run")

    for indices in [(), (0, 0), (-1,), -1]:
        with pytest.raises(ValueError):
            grad(fail, indices)
    for indices in [True, [0], ("0",), None, 0.5]:
        with pytest.raises(TypeError):
            grad(fail, indices)
    with pytest.raises(ValueError):
        grad(fail, 1)(x)
    with pytest.raises(ValueError):
        grad(fail, 1)(x, "not a Tensor")
    with pytest.raises(AutogradError) as err:
        grad(fail, 1)(x, Tensor([1], dtype="int32"))
    assert err.value.kind == "InvalidLeaf"
    nested = grad(lambda a, b: grad(lambda t: t.sum())(a).sum(), (0, 1))
    with pytest.raises(AutogradError) as err:
        nested(x, x)
    assert err.value.kind == "HigherOrderUnsupported"
    exc = LookupError("config failure")

    def f(a, b, *, should_fail):
        if should_fail:
            raise exc
        return (a + b).sum()

    derivative = grad(f, (0, 1))
    with pytest.raises(LookupError) as callback:
        derivative(x, x, should_fail=True)
    assert callback.value is exc
    with ThreadPoolExecutor(max_workers=4) as pool:
        for pair in pool.map(lambda _: derivative(x, x, should_fail=False), range(8)):
            for g in pair:
                np.testing.assert_array_equal(g.numpy(), [1.0, 1.0])


def test_unused_argument_preserves_shape_and_dtype():
    def eval_loss(x, _, y):
        assert x.is_leaf and y.is_leaf
        z = x * y
        return (z + z).sum()

    a = Tensor([1.0, 2.0], dtype="float32")
    b = Tensor.zeros((3, 0), dtype="float64")
    c = Tensor([3.0, 4.0], dtype="float32")
    dc, db, da = grad(eval_loss, (2, 1, 0))(a, b, c)
    assert db.shape == b.shape and db.dtype == b.dtype
    np.testing.assert_array_equal(da.numpy(), [6.0, 8.0])
    np.testing.assert_array_equal(dc.numpy(), [2.0, 4.0])
