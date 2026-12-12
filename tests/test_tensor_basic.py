import operator

import numpy as np
import pytest

from rivet import Tensor


@pytest.mark.parametrize(
    "dtype",
    [
        "uint8",
        "uint32",
        "int16",
        "int32",
        "int64",
        "float16",
        "bfloat16",
        "float32",
        "float64",
    ],
)
def test_scalar_creation_and_extraction(dtype):
    x = Tensor.full((3, 2), 3, dtype=dtype)
    assert x[1, 1].item() == 3
    assert x.ones_like().dtype == x.zeros_like().dtype == dtype
    assert x.zeros_like().shape == (3, 2)
    assert x.zeros_like()[1, 1].item() == 0
    assert x.ones_like()[0, 1].item() == 1
    assert Tensor.arange(1, 6, 2, dtype=dtype)[-1].item() == 5
    assert x.clamp(0, 2)[0, 0].item() == 2
    with pytest.raises(ValueError):
        x[:1, :1].item()


def test_ranges_and_large_integers():
    n = 2**53 + 1
    assert Tensor.full((), n).item() == n
    assert Tensor.arange(n + 4, n - 1, -2).numpy().tolist() == [n + 4, n + 2, n]
    assert (Tensor.full((), n) + 2).item() == n + 2
    with pytest.raises(TypeError):
        _ = Tensor.arange(4) == 1.0
    with pytest.raises(OverflowError):
        Tensor.arange(0.0, 1e300, 1.0, dtype="float64")
    assert Tensor.arange(4).numpy().tolist() == [0, 1, 2, 3]
    assert Tensor.arange(3, 0).size == 0
    assert Tensor.arange(0, 1, 0.25).numpy().tolist() == [0, 0.25, 0.5, 0.75]
    with pytest.raises(ValueError):
        Tensor.arange(0, 3, 0)
    with pytest.raises(OverflowError):
        Tensor.arange(254, 255, 2, dtype="uint8")
    with pytest.raises(OverflowError):
        Tensor.arange(0, float("inf"))
    with pytest.raises(OverflowError):
        Tensor.full((), 2**63, dtype="int64")


def test_views_repeat_and_copy_boundaries():
    x = Tensor.arange(24).reshape((2, 3, 4))
    assert x.unsqueeze(-1).unsqueeze(0).squeeze().same_storage(x)
    assert x.unsqueeze(-1).squeeze(-1).shape == x.shape
    assert x.flatten(start_dim=-2).shape == (2, 12)
    assert x.flatten(end_dim=-2).shape == (6, 4)
    assert x.flatten(-3, -2).shape == (6, 4)
    assert x.flatten_all().same_storage(x)
    assert not x.t().flatten().same_storage(x)
    np.testing.assert_array_equal(x.t().numpy(), x.numpy().swapaxes(1, 2))
    parts = x.chunk(3, dim=-1)
    assert [y.shape[-1] for y in parts] == [2, 1, 1]
    assert all(y.same_storage(x) for y in parts)
    assert x[:0].chunk(4) == []
    assert x[0, 0, 0].flatten().shape == (1,)
    np.testing.assert_array_equal(
        x.repeat((2, 1, 3)).numpy(), np.tile(x.numpy(), (2, 1, 3))
    )
    assert x.repeat((0, 2, 1)).shape == (0, 6, 4)
    y = x.flip([-2, 0])
    np.testing.assert_array_equal(y.numpy(), x.numpy()[::-1, ::-1])
    assert not y.same_storage(x)
    with pytest.raises(ValueError):
        x.chunk(0)
    with pytest.raises(ValueError):
        x.flip([0, -3])


def test_arithmetic_methods_and_operators():
    x = Tensor([2, -3, 4], dtype="int32")
    for op, method, expected in [
        (operator.add, x.add_scalar, [4, -1, 6]),
        (operator.sub, x.sub_scalar, [0, -5, 2]),
        (operator.mul, x.mul_scalar, [4, -6, 8]),
        (operator.truediv, x.div_scalar, [1, -1, 2]),
    ]:
        np.testing.assert_array_equal(op(x, 2).numpy(), expected)
        np.testing.assert_array_equal(method(2).numpy(), expected)
    assert (10 - x).numpy().tolist() == x.rsub_scalar(10).numpy().tolist() == [8, 13, 6]
    assert (11 / x).numpy().tolist() == x.rdiv_scalar(11).numpy().tolist() == [5, -3, 2]
    np.testing.assert_array_equal((2 * x + 1).numpy(), x.affine(2, 1).numpy())
    np.testing.assert_array_equal((1 + x).numpy(), [3, -2, 5])
    np.testing.assert_array_equal(abs(-x).numpy(), x.neg().abs().numpy())
    np.testing.assert_array_equal((x**3).numpy(), [8, -27, 64])
    assert (Tensor.full((), 255, dtype="uint8") + 1).item() == 0
    with pytest.raises(ZeroDivisionError):
        _ = x / 0
    with pytest.raises(ZeroDivisionError):
        _ = 1 / x.zeros_like()
    f = x.astype("float32")
    np.testing.assert_array_equal((f**2).numpy(), f.powf(2).numpy())
    np.testing.assert_array_equal(f.pow(f.ones_like()).numpy(), f.numpy())
    y = f.reshape((3, 1))
    np.testing.assert_array_equal((f**y).numpy(), f.broadcast_pow(y).numpy())
    assert np.isnan(f.powf(0.5).numpy()[1])
    np.testing.assert_allclose(f.elu(0.5).numpy(), [2, 0.5 * np.expm1(-3), 4])
    assert np.isinf((f / 0).numpy()).all()


def test_comparisons_truth_hash_and_where():
    x = Tensor([[1], [-2]], dtype="int64")
    y = Tensor([1, 0, 5], dtype="int64")
    for name in ("eq", "ne", "lt", "le", "gt", "ge"):
        op = getattr(operator, name)
        for other in (y, 1):
            expected = op(x.numpy(), y.numpy() if other is y else 1)
            result = op(x, other)
            assert result.dtype == "uint8"
            np.testing.assert_array_equal(result.numpy(), expected)
            np.testing.assert_array_equal(getattr(x, name)(other).numpy(), expected)
        np.testing.assert_array_equal(
            getattr(x, name + "_scalar")(1).numpy(), op(x.numpy(), 1)
        )
    mask = x > 0
    np.testing.assert_array_equal(mask.where_cond(x, y).numpy(), [[1, 1, 1], [1, 0, 5]])
    np.testing.assert_array_equal(x.mask_fill(mask, 9).numpy(), [[9], [-2]])
    assert bool(mask[0, 0]) and not bool(mask[1, 0])
    assert operator.ne(x, None) is True
    for z in [x, x[:1], x[:0]]:
        with pytest.raises(ValueError):
            bool(z)
    with pytest.raises(TypeError):
        hash(x)


def test_gather_scatter_and_index_add():
    x = Tensor.arange(6).reshape((2, 3))
    ids = Tensor([[2, 1], [0, 1], [2, 0]]).t()
    assert not ids.is_contiguous()
    np.testing.assert_array_equal(x.gather(ids, -1).numpy(), [[2, 0, 2], [4, 4, 3]])
    np.testing.assert_array_equal(
        x.embedding(ids[1]).numpy(), [[3, 4, 5], [3, 4, 5], [0, 1, 2]]
    )
    original = x.numpy().copy()
    np.testing.assert_array_equal(x.scatter(ids, x, -1).numpy(), [[1, 1, 2], [5, 4, 5]])
    np.testing.assert_array_equal(
        x.scatter_add(ids, x, -1).numpy(), [[1, 1, 4], [8, 11, 5]]
    )
    np.testing.assert_array_equal(
        x.index_add(ids[1, :2], x, 0).numpy(), [[0, 1, 2], [6, 9, 12]]
    )
    np.testing.assert_array_equal(
        x.slice_scatter(x[:1], 0, 1).numpy(), [[0, 1, 2], [0, 1, 2]]
    )
    np.testing.assert_array_equal(x.numpy(), original)
    assert x.gather(ids[:, :0], 1).shape == (2, 0)
    assert x.embedding(ids[0, :0]).shape == (0, 3)
    for bad in (-1, 3):
        with pytest.raises(IndexError):
            x.gather(Tensor([[bad], [0]]), 1)
        with pytest.raises(IndexError):
            x.scatter(Tensor([[bad], [0]]), x[:, :1], 1)
    with pytest.raises(IndexError):
        x.slice_scatter(x, 1, 1)


def test_vector_math_handles_strides_and_extremes():
    a = Tensor.arange(8, dtype="float64").reshape((4, 2))
    x = a[:, 1]
    np.testing.assert_allclose(x.dot(x).item(), 84)
    np.testing.assert_allclose(x.norm().item(), np.sqrt(84))
    assert x.norm_l1().item() == 16
    np.testing.assert_allclose(x.outer(x).numpy(), np.outer(x.numpy(), x.numpy()))
    np.testing.assert_allclose(a.t().mv(x).numpy(), a.numpy().T @ x.numpy())
    assert x[:0].dot(x[:0]).item() == 0
    assert x[:0].norm().item() == 0
    for size in (1e200, 1e-200):
        assert Tensor.full(
            (2,), size, dtype="float64"
        ).norm().item() / size == pytest.approx(np.sqrt(2))
    with pytest.raises(ValueError):
        x.dot(x[:2])
