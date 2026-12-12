"""Coordinate views, shared input positions and the stacked grid transpose."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import Expr, grad, linearize, make_ir, vjp, vmap


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("indexing", ["ij", "xy"])
def test_coordinate_grid_views_and_reductions(dtype, indexing):
    x = Tensor([0, 1, 0, 3], dtype=dtype)[1::2]
    y = Tensor([2, 4, 6], dtype=dtype)
    z = Tensor([7, -1], dtype=dtype)
    args = x, y, z

    def grids(*coords):
        return Tensor.meshgrid(coords, indexing=indexing), Tensor.cartesian_grid(
            coords, indexing=indexing
        )

    def expected(*coordinates):
        views = np.meshgrid(*(t.numpy() for t in coordinates), indexing=indexing)
        return views, np.stack(views, -1)

    def check(results, reference):
        views, stacked = results
        for t, a in zip([*views, stacked], [*reference[0], reference[1]], strict=True):
            np.testing.assert_array_equal(t.numpy(), a, strict=True)

    primal, push = linearize(grids, *args)
    baseline = expected(*args)
    check(primal, baseline)
    for original, view in zip(args, primal[0], strict=True):
        assert view.same_storage(original)
    assert primal[1].is_contiguous() and not primal[1].same_storage(x)

    program = make_ir(grids, *args)
    value, staged = program.linearize()(*args)
    check(value, baseline)
    check(program.compile()(*args), baseline)
    assert value[1].is_contiguous()
    directions = x + x, -y, z * 3
    expected_jvp = expected(*directions)
    weights = np.arange(baseline[1].size, dtype=dtype).reshape(baseline[1].shape)
    seed = [v.ones_like() for v in primal[0]], Tensor.from_numpy(weights)
    # A view reduces every broadcast axis except its own coordinate.
    axes = (0, 1, 2) if indexing == "ij" else (1, 0, 2)
    expected_vjp = [
        (weights[..., i] + 1).sum(axis=tuple(j for j in range(3) if j != axis))
        for i, axis in enumerate(axes)
    ]
    for handle in (push.verified(), staged, program.verify_linear()):
        check(handle(*directions), expected_jvp)
        reverse = handle.transpose()
        for t, ref in zip(reverse(seed), expected_vjp, strict=True):
            np.testing.assert_array_equal(t.numpy(), ref, strict=True)
        check(reverse.transpose()(*directions), expected_jvp)
    _, pull = vjp(grids, *args)
    for t, ref in zip(pull(seed), expected_vjp, strict=True):
        np.testing.assert_array_equal(t.numpy(), ref, strict=True)


def test_only_last_coordinate_tracked_empty_axes_and_repeated_inputs():
    first = Tensor([1.0, 2.0])
    last = Tensor([4.0, 6.0, 8.0]).require_grad()
    a, b = Tensor.meshgrid([first, last], indexing="xy")
    assert not a.requires_grad and b.requires_grad
    b.sum().backward()
    np.testing.assert_array_equal(last.grad.numpy(), [2, 2, 2])
    last.zero_grad()
    empty = Tensor.zeros((0,), dtype="float64")
    Tensor.cartesian_grid([empty, last]).sum().backward()
    np.testing.assert_array_equal(last.grad.numpy(), [0, 0, 0])

    def loss(t):
        return Tensor.cartesian_grid([t, t]).square().sum()

    np.testing.assert_array_equal(grad(loss)(first).numpy(), [8.0, 16.0])
    np.testing.assert_array_equal(
        grad(lambda t: grad(loss)(t).sum())(first).numpy(), [8, 8]
    )
    assert first.supports_backward("meshgrid", order=3)
    assert first.supports_backward("cartesian_grid", order=3)


def test_expr_captures_singletons_and_batch_axes():
    fixed = Tensor([2.0, 4.0])
    rows = Tensor([[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]])
    p = make_ir(lambda x: Expr.cartesian_grid([fixed, x], indexing="xy"), rows[0])
    batched = vmap(p)(rows)
    expected = [
        np.stack(np.meshgrid(fixed.numpy(), row, indexing="xy"), -1)
        for row in rows.numpy()
    ]
    np.testing.assert_array_equal(batched.numpy(), np.stack(expected))
    single = make_ir(lambda t: Expr.cartesian_grid([t]), fixed)(fixed)
    assert not single.same_storage(fixed)
    np.testing.assert_array_equal(single.numpy(), fixed.numpy()[:, None])
    empty = Tensor.zeros((0,), dtype=fixed.dtype)
    q = make_ir(lambda v: Expr.meshgrid([fixed, v], indexing="xy"), empty)
    assert [v.shape for v in q(empty)] == [(0, 2), (0, 2)]


def test_disjoint_stacking_preserves_signed_zeros():
    values = Tensor([-0.0, 0.0])

    def f(x):
        return Tensor.cartesian_grid([x, x])

    program = make_ir(f, values).optimized()
    reference = np.stack(np.meshgrid(values.numpy(), values.numpy(), indexing="ij"), -1)
    for fn in (f, program, program.compile(), program.verify_linear()):
        np.testing.assert_array_equal(
            np.signbit(fn(values).numpy()), np.signbit(reference)
        )
