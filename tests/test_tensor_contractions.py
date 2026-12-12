import numpy as np
import pytest

from rivet import Tensor


@pytest.mark.parametrize(
    ("equation", "shapes"),
    [
        ("...ij,...jk->...ik", [(2, 1, 3, 4), (5, 4, 2)]),
        ("...ij,...jk", [(3, 4), (2, 4, 2)]),
        ("ii->", [(0, 0)]),
        ("i...i->...i", [(3, 2, 4, 3)]),
        ("ij,ji->", [(4, 1), (3, 4)]),
        ("i,j->ji", [(3,), (2,)]),
        ("ij,jk,kl->li", [(2, 3), (3, 4), (4, 5)]),
        ("ii,j->j", [(2, 2), (4,)]),
        ("ij,jk->ik", [(4, 0), (0, 2)]),
        (",i->i", [(), (3,)]),
    ],
)
def test_einsum_matches_numpy(equation, shapes):
    xs = [np.arange(np.prod(s), dtype=np.float64).reshape(s) for s in shapes]
    result = Tensor.einsum(equation, [Tensor.from_numpy(x) for x in xs])
    np.testing.assert_allclose(result.numpy(), np.einsum(equation, *xs))


def test_contraction_views_and_axis_validation():
    a = np.arange(27, dtype=np.float32).reshape(3, 3, 3)
    x = Tensor.from_numpy(a)
    for axes in [0, 1, 2, (-1, 0), ([2, 0], [1, 2])]:
        np.testing.assert_array_equal(
            x.tensordot(x, axes).numpy(), np.tensordot(a, a, axes)
        )
    np.testing.assert_array_equal(x.tensordot(x).numpy(), np.tensordot(a, a))
    assert np.shares_memory(x.numpy(), Tensor.einsum("iij->ji", [x]).numpy())
    with pytest.raises(ValueError):
        x.tensordot(x, ([0, -3], [1, 2]))
    for eq in ["i...i...", "abc->cc", "abc->d", "ij"]:
        with pytest.raises(ValueError):
            Tensor.einsum(eq, [x])


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_affine_feature_norm(dtype):
    x = Tensor.from_numpy(np.arange(24, dtype=dtype).reshape(2, 3, 4)).transpose(1, 2)
    a = x.numpy().astype(np.float64)
    w = Tensor.from_numpy(np.array([0.5, 1.0, 1.5], dtype=dtype))
    b = Tensor.from_numpy(np.ones((4, 1), dtype=dtype))
    expected = (a - a.mean((1, 2), keepdims=True)) / np.sqrt(
        a.var((1, 2), keepdims=True) + 1e-5
    )
    np.testing.assert_allclose(
        x.layer_norm((4, 3), w, b).numpy(), (expected * w.numpy() + 1).astype(dtype)
    )
    expected = a / np.sqrt((a * a).mean(-1, keepdims=True) + 1e-5)
    np.testing.assert_allclose(
        x.rms_norm(weight=w).numpy(), (expected * w.numpy()).astype(dtype)
    )
    with pytest.raises(ValueError):
        x.layer_norm(4)
    with pytest.raises(ValueError):
        x.rms_norm(eps=0)
