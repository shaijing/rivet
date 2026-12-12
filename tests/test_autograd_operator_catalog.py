import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import AutogradError, PrimitiveRegistry, grad, make_ir


def test_catalogue_matches_device_queries_and_replaces_old_versions():
    registry = PrimitiveRegistry()
    for dtype in ["float32", "float64", "int64"]:
        x = Tensor(1, dtype=dtype)
        for order in [1, 2, 3]:
            rows = registry.backend_capabilities(dtype, order=order)
            assert len({name for name, _, _ in rows}) == len(rows)
            for name, forward, reverse in rows:
                assert forward == x.supports(name)
                assert reverse == x.supports_backward(name, order=order)
    with pytest.raises(ValueError, match="positive"):
        registry.backend_capabilities("float64", order=0)
    rule = make_ir(lambda x: x, Tensor(1.0))
    registry.register("z", 1, rule)
    a = registry.register("a", 1, rule)
    z = registry.register("z", 2, rule)
    assert registry.extensions == [a, z]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_piecewise_boundaries_and_two_sided_rejections(dtype):
    x = Tensor([-1, 0, 1], dtype=dtype)
    t = x.require_grad()
    y = x.ones_like()
    for name in ["floor", "ceil", "round", "trunc", "sign"]:
        with pytest.raises(AutogradError, match="BackwardUnsupported"):
            getattr(t, name)()
    for name in ["fmod", "remainder", "floor_divide"]:
        for lhs, rhs in [(t, y), (y, t), (t, 1.0)]:
            with pytest.raises(AutogradError, match="BackwardUnsupported"):
                getattr(lhs, name)(rhs)
    assert t.grad is None
    ids = Tensor([0, 0, 1], dtype="int64")

    def loss(z):
        return (z.abs() + z.maximum(0.0)).index_select(ids, 0).sum()

    np.testing.assert_array_equal(grad(loss)(x).numpy(), [-2, 0.5, 0])
