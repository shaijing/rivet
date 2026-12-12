"""Dense Hessians follow output, first input, second input axis order."""

from collections import OrderedDict

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import AutogradError, grad, hessian, hvp, vjp


@pytest.mark.parametrize("chunk", [1, 2, 5, 32])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_noncontiguous_output_and_reversed_mixed_blocks(chunk, dtype):
    a = np.arange(1, 7, dtype=dtype).reshape(3, 2).T
    b = np.array([3, -1, 4], dtype=dtype)
    x = Tensor.from_numpy(a.T).t()
    y = Tensor.from_numpy(b)
    assert not x.is_contiguous()
    calls = []

    def mapping(t, s, *, scale):
        calls.append(1)
        return (scale * t.square() * s).t()

    blocks = hessian(mapping, (1, 0), chunk_size=chunk)(x, y, scale=2)
    assert calls == [1]
    (yy, yx), (xy, xx) = blocks
    mixed = np.zeros((3, 2, 3, 2, 3), dtype=dtype)
    second = np.zeros((3, 2, 2, 3, 2, 3), dtype=dtype)
    for i, j in np.ndindex(a.shape):
        mixed[j, i, j, i, j] = 4 * a[i, j]
        second[j, i, i, j, i, j] = 4 * b[j]
    np.testing.assert_array_equal(
        yy.numpy(), np.zeros((3, 2, 3, 3), dtype=dtype), strict=True
    )
    np.testing.assert_array_equal(yx.numpy(), mixed, strict=True)
    np.testing.assert_array_equal(
        xy.numpy(), mixed.transpose(0, 1, 3, 4, 2), strict=True
    )
    np.testing.assert_array_equal(xx.numpy(), second, strict=True)


def test_output_tree_multiplies_both_parameter_trees_and_keeps_outer_derivatives():
    x = Tensor([2.0, -1.0], dtype="float64")
    p = OrderedDict(
        weights=[x, {"bias": Tensor(3.0, dtype=x.dtype)}], config=(1, "tag")
    )
    calls = []

    def mapping(params):
        calls.append(1)
        a, b = params["weights"]
        z = a.square() * b["bias"]
        return {"values": [z, (z.sum(), z)], "label": "train", "empty": {}}

    h = hessian(mapping, chunk_size=1)
    result = h(p)
    assert calls == [1]
    assert result["label"] is None and result["empty"] == {}
    block, (total, repeated) = result["values"]
    for tree in (block, total, repeated):
        assert type(tree) is OrderedDict and list(tree) == list(p)
        assert tree["config"] == (None, None)
        first, second = tree["weights"]
        assert first["config"] == second["bias"]["config"] == (None, None)
        mixed = first["weights"][1]["bias"]
        transposed = second["bias"]["weights"][0]
        expected = np.array([4.0, -2.0])
        if tree is not total:
            expected = np.diag(expected)
        np.testing.assert_array_equal(mixed.numpy(), expected, strict=True)
        np.testing.assert_array_equal(transposed.numpy(), expected, strict=True)

    def penalty(t):
        params = OrderedDict(weights=[t, p["weights"][1]], config=p["config"])
        return h(params)["values"][0]["weights"][0]["weights"][1]["bias"].square().sum()

    np.testing.assert_array_equal(grad(penalty)(x).numpy(), [16.0, -8.0])
    assert calls == [1, 1]


def test_budget_counts_every_output_including_repeated_and_constant_leaves():
    a = Tensor([2.0, 4.0], dtype="float32")
    b = Tensor([1.0, 3.0, 5.0], dtype="float64")
    calls = []

    def mapping(x, y):
        calls.append(1)
        z = x.square()
        return z, [z, y.square().sum(), y.detach(), y[:0]]

    # 8 output elements and 5 input elements, with 32 bytes per gradient.
    budget = (2 + 2 + 1 + 3) * (2 + 3) * (2 * 4 + 3 * 8)
    with pytest.raises(ValueError, match="max_bytes"):
        hessian(mapping, (0, 1), chunk_size=2, max_bytes=budget - 1)(a, b)
    assert calls == [1]
    z, (other, total, constant, empty) = hessian(
        mapping, (0, 1), chunk_size=2, max_bytes=budget
    )(a, b)
    assert calls == [1, 1]
    nbytes = 0
    for block, shape in zip(
        (z, other, total, constant, empty), ((2,), (2,), (), (3,), (0,)), strict=True
    ):
        for i, first in enumerate((a, b)):
            for j, second in enumerate((a, b)):
                leaf = block[i][j]
                assert leaf.shape == shape + first.shape + second.shape
                assert leaf.dtype == first.dtype
                nbytes += leaf.numpy().nbytes
                if i != j or block is constant:
                    np.testing.assert_array_equal(leaf.numpy(), np.zeros(leaf.shape))
    assert nbytes == budget
    np.testing.assert_array_equal(total[1][1].numpy(), 2 * np.eye(3))


def test_zero_output_elements_need_no_dense_budget():
    x = Tensor.ones((2, 3), dtype="float64")
    calls = []

    def empty(t):
        calls.append(1)
        return (t[:0], {"column": t[:, :0]})

    rows, columns = hessian(empty, max_bytes=0)(x)
    assert calls == [1]
    assert rows.shape == (0, 3, 2, 3, 2, 3)
    assert columns["column"].shape == (2, 0, 2, 3, 2, 3)
    empty_input = Tensor.zeros((2, 0), dtype=x.dtype)
    assert hessian(lambda t: t.sum(1), max_bytes=0)(empty_input).shape == (
        2,
        2,
        0,
        2,
        0,
    )


def test_vector_hessian_preserves_scalar_grad_hvp_and_seed_contracts():
    x = Tensor([1.5, -2.5], dtype="float64")
    direction = Tensor([2.0, -3.0], dtype=x.dtype)
    weights = Tensor([0.5, 4.0], dtype=x.dtype)

    def f(t):
        return t**3

    h = hessian(f)(x)
    expected = np.einsum("ijk,i,k->j", h.numpy(), weights.numpy(), direction.numpy())
    actual = hvp(lambda t: (f(t) * weights).sum(), x, direction)
    np.testing.assert_array_equal(actual.numpy(), expected)
    _, pull = vjp(f, x)
    for call in (lambda: grad(f)(x), lambda: hvp(f, x, direction), pull.apply_scalar):
        with pytest.raises(AutogradError) as caught:
            call()
        assert caught.value.kind == "SeedMismatch"


def test_jacobian_alias_and_empty_hessian_skip_large_basis():
    from rivet.autograd import jacobian

    x = Tensor([1.0, 2.0], dtype="float64")
    np.testing.assert_array_equal(jacobian(Tensor.square)(x).numpy(), np.diag([2, 4]))
    huge = x[0].broadcast_to((1 << 27,))
    assert hessian(lambda t: t[:0], max_bytes=0)(huge).shape == (0, 1 << 27, 1 << 27)
