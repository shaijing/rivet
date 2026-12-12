"""Logical-index adjoints for basic slicing, gather and overlapping windows."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import AutogradError, grad, no_grad, vjp


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    "key",
    [
        1,
        (None, -1, ..., slice(2, None, -2)),
        (slice(None, None, -1), None, slice(1, 4, 2), slice(None, None, -1)),
        (slice(0, 0), ..., None),
        (1, 1, 0),
        (...,),
    ],
)
def test_basic_indexing_preserves_logical_order(dtype, key):
    raw = np.arange(5 * 6 * 4, dtype=dtype).reshape(5, 6, 4)
    x = Tensor.from_numpy(raw)[1:4, 1:6, :].transpose(0, 2)
    array = raw[1:4, 1:6, :].swapaxes(0, 2)
    y, pb = vjp(lambda t: t[key], x)
    np.testing.assert_array_equal(y.numpy(), array[key])
    values = np.arange(1, y.size + 1, dtype=dtype).reshape(y.shape)
    np_seed = Tensor.from_numpy(values)
    expected = np.zeros_like(array)
    expected[key] += values
    result = pb(np_seed)
    assert result.shape == x.shape
    np.testing.assert_array_equal(result.numpy(), expected)


@pytest.mark.parametrize("offset, axes", [(1, (2, 0)), (-1, (0, 2)), (4, (1, 0))])
def test_strided_diagonal_and_reversed_slice(offset, axes):
    x = Tensor.ones((4, 3, 5), dtype="float64").require_grad()
    d = x.narrow(0, 1, 3)[:, ::-1, :].diagonal(offset, *axes)
    # Build the reference mapping by applying the forward operations to
    # row-major labels, including diagonal's trailing output dimension.
    labels = np.arange(4 * 3 * 5).reshape(4, 3, 5)
    positions = np.diagonal(labels[1:, ::-1, :], offset, *axes)
    seed = np.arange(1, positions.size + 1, dtype="float64").reshape(positions.shape)
    d.backward(Tensor.from_numpy(seed.T.copy()).transpose(0, 1))
    expected = np.zeros(labels.size)
    expected[positions] = seed
    np.testing.assert_array_equal(x.grad.numpy(), expected.reshape(x.shape))


def test_gather_prefix_and_repeated_index_select():
    x = Tensor.ones((3, 4), dtype="float32").require_grad()
    ids = Tensor([[1, 0], [1, 3], [0, 3]], dtype="int64").transpose(0, 1)
    y = x.gather(ids, -1)
    seed = Tensor([[1, 2], [3, 4], [5, 6]], dtype="float32").transpose(0, 1)
    y.backward(seed)
    np.testing.assert_array_equal(
        x.grad.numpy(), [[5, 4, 0, 0], [2, 0, 0, 10], [0, 0, 0, 0]]
    )
    assert ids.grad is None
    x.zero_grad()
    x.index_select(ids[0], 0).sum().backward()
    np.testing.assert_array_equal(x.grad.numpy(), [[1] * 4, [2] * 4, [0] * 4])
    assert ids.grad is None
    with pytest.raises(AutogradError):
        x.index_select(x[0], 0)


def test_overlapping_windows_accumulate_into_original():
    x = Tensor.ones((3,), dtype="float64")
    dx = grad(lambda t: t.unfold(0, 2, 1).sum())(x)
    np.testing.assert_array_equal(dx.numpy(), [1, 2, 1])
    leaf = x.require_grad()
    z = leaf.broadcast_to((2, 3)).unfold(-1, 2, 1)
    z[:, :, ::-1].sum().backward()
    np.testing.assert_array_equal(leaf.grad.numpy(), [2, 4, 2])
    with no_grad():
        assert not leaf[:].requires_grad
        assert not leaf.narrow(0, 0, 3).requires_grad
        assert not z.diagonal().requires_grad


def test_chain_against_torch():
    torch = pytest.importorskip("torch")
    x = np.arange(4 * 5, dtype="float64").reshape(4, 5)
    a = Tensor.from_numpy(x).require_grad()
    b = torch.tensor(x, requires_grad=True)
    ids = np.array([3, 1, 1], dtype="int64")
    t = a.index_select(Tensor.from_numpy(ids), 0).transpose(0, 1)[1::2]
    r = b.index_select(0, torch.from_numpy(ids)).transpose(0, 1)[1::2]
    t.unfold(1, 2, 1).diagonal(0, 1, 2).square().sum().backward()
    r.unfold(1, 2, 1).diagonal(0, 1, 2).square().sum().backward()
    np.testing.assert_array_equal(a.grad.numpy(), b.grad.numpy())
