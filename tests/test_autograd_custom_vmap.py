"""Whole-batch custom rules receive normalized axes and run exactly once."""

import numpy as np
import pytest

from rivet import Generator, Tensor
from rivet.autograd import custom_vmap, grad, vmap


@pytest.mark.parametrize("n", [0, 1, 32, 1024])
def test_tree_rule_normalizes_axes_and_broadcasts_shared_results(n):
    calls = []

    @custom_vmap
    def model(p, *, offset):
        return {"y": p["x"] * p["w"] + offset, "shared": (p["w"], p["w"])}

    @model.def_vmap
    def batch(size, flags, p, *, offset):
        calls.append(size)
        assert flags == ({"x": True, "w": False},)
        assert p["x"].shape == (n, 2) and p["w"].shape == (2,)
        return model(p, offset=offset), {"shared": (False, False), "y": True}

    x = Tensor.ones((2, n), dtype="float64")
    w = Tensor([2.0, -1.0])
    mapped = vmap(
        model, in_axes=({"w": None, "x": -1},), out_axes={"shared": (None, 1), "y": -1}
    )
    result = mapped({"x": x, "w": w}, offset=0.5)
    assert calls == [n]
    assert result["shared"][0].same_storage(w)
    expected = np.broadcast_to(w.numpy()[:, None], (2, n))
    np.testing.assert_array_equal(result["y"].numpy(), expected + 0.5)
    np.testing.assert_array_equal(result["shared"][1].numpy(), expected)
    dw = grad(lambda t: mapped({"x": x, "w": t}, offset=0.0)["y"].square().sum())(w)
    np.testing.assert_array_equal(dw.numpy(), [4 * n, -2 * n])
    assert calls == [n, n]


def test_nested_rule_matches_explicit_map_and_differentiates():
    calls = []
    square = custom_vmap(Tensor.square)

    @square.def_vmap
    def batch(size, flags, x):
        calls.append((size, flags))
        return x.square(), True

    x = Tensor.from_numpy(np.arange(12.0).reshape(2, 3, 2))
    mapped = vmap(vmap(square))
    np.testing.assert_array_equal(
        mapped(x).numpy(), vmap(vmap(Tensor.square))(x).numpy()
    )
    assert calls == [(3, (True,))] * 2
    np.testing.assert_array_equal(
        grad(lambda t: mapped(t).sum())(x).numpy(), 2 * x.numpy()
    )


def test_invalid_rule_results_and_callback_failure_do_not_poison_later_calls():
    x = Tensor.ones((3, 2), dtype="float64")
    f = custom_vmap(Tensor.square)
    mapped = vmap(f)
    with pytest.raises(ValueError, match="def_vmap"):
        mapped(x)
    f.def_vmap(lambda n, flags, t: (t[0], True))
    with pytest.raises(ValueError, match="leading batch"):
        mapped(x)
    f.def_vmap(lambda n, flags, t: (t, True))
    with pytest.raises(ValueError, match="output axis"):
        vmap(f, out_axes=None)(x)
    f.def_vmap(lambda n, flags, t: (t, 1))
    with pytest.raises(TypeError):
        mapped(x)

    def fail(n, flags, *values):
        raise LookupError("rule failed")

    f.def_vmap(fail)
    with pytest.raises(ValueError, match="same length"):
        mapped(x, x[0])
    with pytest.raises(LookupError, match="rule failed"):
        mapped(x)
    rng = Generator(123)
    f.def_vmap(lambda n, flags, t: (t.rand_like(generator=rng), True))
    with pytest.raises(ValueError, match="random"):
        mapped(x)
    assert rng.state == 123
    x.rand_like(generator=rng)
    assert rng.state != 123
    f.def_vmap(lambda n, flags, t: (t.square(), True))
    np.testing.assert_array_equal(mapped(x).numpy(), x.numpy())
    with pytest.raises(ValueError, match="strategy"):
        vmap(f, strategy="program")
