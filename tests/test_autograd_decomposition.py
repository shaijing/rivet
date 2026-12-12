"""Real decompositions and the derivative of each returned factor."""

import math

import numpy as np
import pytest

from rivet import Tensor, linalg
from rivet.autograd import grad, jvp, vjp


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_matrix_functions_jordan_block_and_zero_power(dtype):
    a = np.array([[2.0, 4.0], [0.0, 2.0]], dtype=dtype)
    x = Tensor.from_numpy(a)
    identity = Tensor.from_numpy(np.eye(2, dtype=dtype))
    y, dy = jvp(linalg.matrix_exp, x, identity)
    expected = math.exp(2.0) * np.array([[1, 4], [0, 1]])
    for value in (y, dy):
        np.testing.assert_allclose(value.numpy(), expected, rtol=1e-6)
    for power in [-3, -1, 0, 1, 4, 17]:
        y, dy = jvp(lambda t, p=power: linalg.matrix_power(t, p), x, x)
        reference = np.linalg.matrix_power(a, power)
        np.testing.assert_allclose(y.numpy(), reference, rtol=1e-6)
        np.testing.assert_allclose(dy.numpy(), power * reference, rtol=1e-6)
    bad = Tensor([[np.nan, np.inf], [-np.inf, np.nan]], dtype=dtype)
    y, dy = jvp(lambda t: linalg.matrix_power(t, 0), bad, bad)
    np.testing.assert_array_equal(y.numpy(), np.eye(2))
    np.testing.assert_array_equal(dy.numpy(), np.zeros((2, 2)))


@pytest.mark.parametrize("shape", [(3, 2), (2, 3), (2, 4, 3), (3, 3)])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_reduced_factor_shapes_pivot_and_sign_conventions(shape, dtype):
    rng = np.random.default_rng(842)
    x = rng.normal(size=shape).astype(dtype)
    x = np.swapaxes(x, -1, -2)
    m, n = x.shape[-2:]
    k = min(m, n)
    q, r = linalg.qr(x)
    assert q.shape == (*x.shape[:-2], m, k) and r.shape == (*x.shape[:-2], k, n)
    assert np.all(np.diagonal(r, axis1=-2, axis2=-1) > 0)
    p, lower, upper = linalg.lu(x)
    u, s, vh = linalg.svd(x)
    assert s.shape == (*x.shape[:-2], k)
    assert np.all(s[..., 1:] <= s[..., :-1])
    pivots = np.argmax(np.abs(u), axis=-2, keepdims=True)
    assert np.all(np.take_along_axis(u, pivots, axis=-2) > 0)
    for recovered in (q @ r, p @ lower @ upper, (u * s[..., None, :]) @ vh):
        np.testing.assert_allclose(recovered, x, rtol=3e-6, atol=1e-6)
    for vectors in (q, u, vh.swapaxes(-1, -2)):
        product = vectors.swapaxes(-1, -2) @ vectors
        np.testing.assert_allclose(
            product, np.broadcast_to(np.eye(k), product.shape), atol=1e-6
        )
    np.testing.assert_allclose(s, np.linalg.svd(x, compute_uv=False), rtol=3e-6)
    np.testing.assert_allclose(linalg.pinv(x), np.linalg.pinv(x), rtol=3e-5, atol=3e-6)
    b = rng.normal(size=(m, 2)).astype(dtype)
    np.testing.assert_allclose(
        linalg.lstsq(x, b), np.linalg.pinv(x) @ b, rtol=3e-5, atol=3e-6
    )


@pytest.mark.parametrize("function", [linalg.qr, linalg.lu, linalg.svd, linalg.eigh])
def test_all_factors_against_central_difference_and_adjoint(function):
    rng = np.random.default_rng(1403)
    a = rng.normal(size=(3, 3))
    d = rng.normal(size=a.shape)
    x, v = Tensor.from_numpy(a), Tensor.from_numpy(d)
    y, tangents = jvp(function, x, v)
    h = 1e-6
    plus, minus = function(a + h * d), function(a - h * d)
    seeds = tuple(Tensor.from_numpy(rng.normal(size=t.shape)) for t in y)
    for dy, p, m in zip(tangents, plus, minus, strict=True):
        np.testing.assert_allclose(dy.numpy(), (p - m) / (2 * h), rtol=1e-6, atol=2e-8)
    dx = vjp(function, x)[1](seeds)
    lhs = sum((w * t).sum().item() for w, t in zip(seeds, tangents, strict=True))
    assert (v * dx).sum().item() == pytest.approx(lhs, rel=1e-9, abs=1e-10)


@pytest.mark.parametrize("gap", [1.0, 1e-5, 1e-10])
def test_off_diagonal_sensitivity_at_diagonal_matrices(gap):
    high = 1.0 + gap
    actual_gap = high - 1.0
    d = Tensor([[0.0, 0.0], [1.0, 0.0]])
    a = Tensor([[1.0, np.nan], [0.0, high]])
    (w, q), (dw, dq) = jvp(linalg.eigh, a, d)
    np.testing.assert_array_equal(w.numpy(), [1, high])
    np.testing.assert_array_equal(q.numpy(), np.eye(2))
    np.testing.assert_array_equal(dw.numpy(), np.zeros(2))
    anti = np.array([[0.0, 1.0], [-1.0, 0.0]])
    np.testing.assert_allclose(dq.numpy(), anti / actual_gap, rtol=2e-6)
    _, pull = vjp(linalg.eigh, a)
    da = pull((dw, d))
    np.testing.assert_allclose(da.numpy(), -d.numpy() / actual_gap, rtol=2e-6)
    b = Tensor([[high, 0.0], [0.0, 1.0]])
    _, (du, ds, dvh) = jvp(linalg.svd, b, d)
    np.testing.assert_array_equal(ds.numpy(), np.zeros(2))
    np.testing.assert_allclose(du.numpy(), -high * anti / (high**2 - 1), rtol=2e-6)
    np.testing.assert_allclose(dvh.numpy(), anti / (high**2 - 1), rtol=2e-6)


def test_empty_batches_and_differentiability_domain():
    empty = np.empty((0, 3, 2))
    assert linalg.qr(empty)[1].shape == (0, 2, 2)
    assert linalg.lu(empty)[0].shape == (0, 3, 3)
    assert linalg.svd(empty)[1].shape == (0, 2)
    assert linalg.pinv(empty).shape == (0, 2, 3)
    for f in [linalg.eigvalsh, linalg.svdvals]:
        np.testing.assert_array_equal(f(np.eye(3)), np.ones(3))
        with pytest.raises(RuntimeError, match="repeated"):
            grad(lambda x, f=f: f(x).sum())(Tensor.from_numpy(np.eye(3)))
        with pytest.raises(RuntimeError, match="finite"):
            f(np.diag([np.inf, 1.0]))
    singular = Tensor([[1.0, 2.0], [2.0, 4.0]])
    for f in [linalg.qr, linalg.lu, linalg.pinv, linalg.svd]:
        with pytest.raises(RuntimeError):
            f(singular.require_grad())
    np.testing.assert_allclose(linalg.svdvals(singular).numpy(), [5, 0], atol=1e-13)


def test_general_eig_real_simple_spectrum_and_nonnormal_adjoint():
    a = np.array([[1.0, 0.3, 0.1], [0.0, 2.0, -0.4], [0.0, 0.0, 4.0]])
    h = 1e-6
    d = np.random.default_rng(112).normal(size=(3, 3))
    x = Tensor.from_numpy(a.copy())
    v = Tensor.from_numpy(d.copy())
    (w, q), (dw, dq) = jvp(linalg.eig, x, v)
    np.testing.assert_allclose(w.numpy(), [1, 2, 4])
    np.testing.assert_allclose(a @ q.numpy(), q.numpy() * w.numpy(), atol=1e-13)
    np.testing.assert_allclose(np.linalg.norm(q.numpy(), axis=0), 1.0)
    plus = linalg.eig(a + h * d)
    minus = linalg.eig(a - h * d)
    for t, p, m in zip((dw, dq), plus, minus, strict=True):
        np.testing.assert_allclose(t.numpy(), (p - m) / (2 * h), rtol=1e-6, atol=1e-8)
    g = vjp(linalg.eig, x)[1]((w, v))
    assert (g * v).sum().item() == pytest.approx(
        (w * dw).sum().item() + (v * dq).sum().item()
    )
    with pytest.raises(RuntimeError, match="non-real"):
        linalg.eig(np.array([[0.0, 1.0], [-1.0, 0.0]]))
    with pytest.raises(RuntimeError, match="repeated|defective"):
        linalg.eig(np.array([[1.0, 1.0], [0.0, 1.0]]))


@pytest.mark.parametrize("transpose", [False, True])
def test_untracked_rank_deficient_least_squares_and_pseudoinverse(transpose):
    a = np.array([[1.0, 2.0], [2.0, 4.0], [-3.0, -6.0]])
    if transpose:
        a = a.T
    b = np.ones(a.shape[0])
    np.testing.assert_allclose(linalg.pinv(a), np.linalg.pinv(a), atol=1e-13)
    np.testing.assert_allclose(
        linalg.lstsq(a, b), np.linalg.lstsq(a, b, rcond=None)[0], atol=1e-13
    )


def test_small_residual_can_rotate_nearly_repeated_eigenvectors():
    gap = 2.0**-46
    a = np.array([[1, gap / 4], [gap / 4, 1.0 + gap]])
    q = linalg.eigh(a)[1]
    theta = 0.5 * math.atan(0.5)
    s, c = math.sin(theta), math.cos(theta)
    np.testing.assert_allclose(q, [[c, s], [-s, c]], atol=1e-13)
    live = linalg.eigh(Tensor.from_numpy(a).require_grad())[1]
    np.testing.assert_array_equal(live.detach().numpy(), q)
