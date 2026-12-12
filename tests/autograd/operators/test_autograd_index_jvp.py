"""Direct tangents through selections, overwrites, masks and padding."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import grad, linearize


def direct(f, *directions):
    _, push = linearize(f, *(d.zeros_like() for d in directions))
    actions, stats = push.apply_with_stats(*directions)
    assert stats.direct > 0
    assert not stats.local_transposes
    assert stats.basis_rows == 0
    return tuple(a.numpy() for a in actions)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_views_gather_and_overlapping_windows(dtype):
    d = Tensor([[1, 2], [3, 4], [5, 6]], dtype=dtype).t()
    ids = Tensor([2, 0, 2], dtype="int64")

    def f(x):
        return (
            x[:, ::-2],
            x.index_select(ids, 1),
            x.gather(ids.unsqueeze(0), 1),
            x.unfold(1, 2, 1).fold(1, 3, 1),
            x[:0],
            x[[1, 0, 1], [0, 2, 0]],
        )

    a, b, c, e, empty, mixed = direct(f, d)
    np.testing.assert_array_equal(a, [[5, 1], [6, 2]])
    np.testing.assert_array_equal(b, [[5, 1, 5], [6, 2, 6]])
    np.testing.assert_array_equal(c, [[5, 1, 5]])
    np.testing.assert_array_equal(e, [[1, 6, 5], [2, 8, 6]])
    assert empty.shape == (0, 3)
    np.testing.assert_array_equal(mixed, [2, 5, 2])


def test_repeated_writes_and_reverse_slice():
    d = Tensor([1.0, 2.0, 3.0])
    e = Tensor([4.0, 5.0, 6.0])
    ids = Tensor([0, 2, 0], dtype="int64")
    nd = ids.unsqueeze(1)

    def f(a, b):
        return (
            a.scatter(ids, b, 0),
            a.scatter_nd(nd, b, add=False),
            a.scatter_add(ids, b, 0),
            a.index_add(ids, b, 0),
            a.scatter_nd(nd, b, add=True),
            a.gather_nd(nd),
            a.slice_assign(slice(None, None, -2), b[:2]),
        )

    actions = direct(f, d, e)
    for out in actions[:2]:
        np.testing.assert_array_equal(out, [6, 2, 5])
    for out in actions[2:5]:
        np.testing.assert_array_equal(out, [11, 2, 8])
    np.testing.assert_array_equal(actions[5], [1, 3, 1])
    np.testing.assert_array_equal(actions[6], [5, 2, 4])


def test_mask_and_padding_ignore_inactive_values():
    flags = Tensor([[1, 0, 7], [0, 0, 0]], dtype="uint8")

    def masked(x):
        return (
            x.mask_select(flags),
            x.masked_sum(flags, 1),
            x.masked_mean(flags, 1, keepdim=True),
            x.masked_sum(flags, (0, 1)),
        )

    a, b, c, total = direct(masked, Tensor([[2.0, np.nan, 4.0]]))
    np.testing.assert_array_equal(a, [2, 4])
    np.testing.assert_array_equal(b, [6, 0])
    np.testing.assert_array_equal(c, [[3], [0]])
    assert total.item() == 6

    def padded(x):
        return (
            x.pad([(1, 1)], "constant", value=np.nan),
            x.pad([(2, 1)], "reflect"),
            Tensor.pad_sequence([x[:1], x], -1.0, padding_side="left"),
            Tensor.stack_padded([x, x[:1]], (4,), np.nan),
        )

    a, b, c, e = direct(padded, Tensor([1.0, 2.0, 3.0]))
    np.testing.assert_array_equal(a, [0, 1, 2, 3, 0])
    np.testing.assert_array_equal(b, [3, 2, 1, 2, 3, 2])
    np.testing.assert_array_equal(c, [[0, 0, 1], [1, 2, 3]])
    np.testing.assert_array_equal(e, [[1, 2, 3, 0], [1, 0, 0, 0]])


def test_forward_over_reverse_also_uses_direct_rules():
    ids = Tensor([[2, 0, 2]], dtype="int64")
    mask = Tensor([1, 0, 1], dtype="uint8")

    def f(x):
        return (
            grad(lambda z: z.gather(ids, 1).square().sum())(x),
            grad(lambda z: z.mask_select(mask).square().sum())(x),
            grad(lambda z: z.pad([(1, 1)], "edge").square().sum())(x),
            grad(lambda z: z[:, :2].square().sum())(x),
            grad(lambda z: z[[0, 0, 1], [1, 1, 2]].square().sum())(x),
        )

    a, b, c, e, mixed = direct(f, Tensor.ones((2, 3), dtype="float64"))
    np.testing.assert_array_equal(a, [[2, 0, 4], [0, 0, 0]])
    np.testing.assert_array_equal(b, [[2, 0, 2], [2, 0, 2]])
    np.testing.assert_array_equal(c, [[4, 2, 4], [4, 2, 4]])
    np.testing.assert_array_equal(e, [[2, 2, 0], [2, 2, 0]])
    np.testing.assert_array_equal(mixed, [[0, 4, 0], [0, 0, 2]])


def test_joint_padding_handles_aliases_and_inactive_longest_sequence():
    d = Tensor([2.0, 3.0], dtype="float32")
    fixed = Tensor.ones((4,), dtype=d.dtype)

    def f(x):
        return Tensor.pad_sequence([x, fixed, x], np.nan, padding_side="left")

    _, push = linearize(f, d)
    action, stats = push.apply_with_stats(d)
    assert stats.direct == 1
    assert not stats.local_transposes
    assert stats.basis_rows == 0
    np.testing.assert_array_equal(
        action.numpy(), [[0, 0, 2, 3], [0, 0, 0, 0], [0, 0, 2, 3]]
    )


def test_ignored_duplicate_sources_have_zero_sensitivity():
    ids = Tensor([0, 2, 0], dtype="int64")
    x = Tensor([0.0, 0.0, 0.0])
    d = Tensor([np.nan, 2.0, 5.0])

    def f(t):
        return x.scatter(ids, t, 0), x.scatter_nd(ids.unsqueeze(1), t, add=False)

    _, push = linearize(f, x)
    for result in push(d):
        np.testing.assert_array_equal(result.numpy(), [5, 0, 2])

    def loss(direction):
        a, b = push(direction)
        return (a + b).sum()

    np.testing.assert_array_equal(grad(loss)(d).numpy(), [0, 2, 2])
