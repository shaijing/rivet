"""Exclusive ownership and fallback for donated native input tensors."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import DonationBuffer, TensorSpec, grad, jit, make_ir, vjp


def vector():
    return Tensor([2.0, 3.0, 4.0])


def square():
    return make_ir(lambda x: x.square(), vector()).compile()


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_native_cache_rebinds_storage_and_preserves_input_tree(dtype):
    calls = []
    constant = Tensor.ones((129,), dtype=dtype)

    def model(bias, params):
        calls.append(1)
        return {"result": params["x"].square() + bias + constant}

    f = jit(model)
    spec = TensorSpec((129,), dtype=dtype)
    bias = Tensor(1.0, dtype=dtype)
    p = f.lower(bias, {"x": spec})
    for offset in [1, 7, -3]:
        data = np.arange(129) + offset
        offer = DonationBuffer(Tensor(data.tolist(), dtype=dtype))
        alias = offer
        assert not alias.consumed
        result, reused = p.run_donated(bias, {"x": offer})
        assert reused and alias.consumed
        np.testing.assert_array_equal(result["result"].numpy(), data**2 + 2)
        with pytest.raises(RuntimeError, match="consumed"):
            p.run_donated(bias, {"x": alias})
        assert f.lower(bias, {"x": spec}) is p
    assert calls == [1]


def test_aliases_offset_views_and_live_residuals_are_preserved():
    p = square()
    x = vector()
    y, reused = p.run_donated(DonationBuffer(x))
    assert not reused and not y.same_storage(x)
    np.testing.assert_array_equal(x.numpy(), [2, 3, 4])
    np.testing.assert_array_equal(y.numpy(), [4, 9, 16])
    assert not p.run_donated(DonationBuffer(Tensor([1.0, 2.0, 3.0, 4.0])[1:]))[1]
    assert not p.run_donated(DonationBuffer(Tensor([2.0, -1.0, 3.0, -1.0, 4.0])[::2]))[
        1
    ]

    factor = vector()
    _, pull = vjp(lambda t, weight=factor: t * weight, x)
    offer = DonationBuffer(factor)
    del factor
    assert not p.run_donated(offer)[1]
    np.testing.assert_array_equal(pull(x.ones_like()).numpy(), [2, 3, 4])
    # With all original owners gone an ordinary offer is reusable.
    offer = DonationBuffer(x)
    del x, pull
    assert p.run_donated(offer)[1]


def test_outer_transform_and_nonpointwise_schedules_fall_back():
    p = square()

    def loss(t):
        assert not p.run_donated(DonationBuffer(vector()))[1]
        out, reused = p.run_donated(DonationBuffer(t))
        assert not reused
        return out.sum()

    np.testing.assert_array_equal(grad(loss)(vector()).numpy(), [4, 6, 8])
    for f in [lambda t: t, lambda t: t.sum(), lambda t: (t.square(), -t)]:
        program = make_ir(f, vector()).compile()
        assert not program.run_donated(DonationBuffer(vector()))[1]
    matrix = make_ir(lambda t: t.T, TensorSpec((2, 2))).compile()
    actual, reused = matrix.run_donated(
        DonationBuffer(Tensor([[1.0, 2.0], [3.0, 4.0]]))
    )
    assert not reused
    np.testing.assert_array_equal(actual.numpy(), [[1, 3], [2, 4]])


def test_single_consumer_across_threads_and_failure_semantics():
    p = square()
    offer = DonationBuffer(vector())

    def invoke(_):
        try:
            return p.run_donated(offer)[1]
        except RuntimeError as exc:
            assert "consumed" in str(exc)
            return False

    with ThreadPoolExecutor(4) as pool:
        assert sum(pool.map(invoke, range(16))) == 1
    assert offer.consumed
    bad = DonationBuffer(Tensor(1.0))
    with pytest.raises(ValueError):
        p.run_donated(bad)
    assert bad.consumed
    with pytest.raises(ValueError, match="exactly one"):
        p.run_donated(vector())
    pair = make_ir(lambda a, b: a + b, vector(), vector()).compile()
    duplicate = DonationBuffer(vector())
    with pytest.raises(ValueError, match="exactly one"):
        pair.run_donated(duplicate, duplicate)
    assert not duplicate.consumed
    result, reused = pair.run_donated(duplicate, vector())
    assert reused
    np.testing.assert_array_equal(result.numpy(), [4, 6, 8])
