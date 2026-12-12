"""Direct tangent rules for fused and structured matrix operations."""

from itertools import product

import numpy as np
import pytest
from test_autograd_affine import CASES, view

from rivet import Tensor, linalg
from rivet.autograd import grad, jvp, linearize


def direct(fn, inputs, directions):
    _, push = linearize(fn, *inputs)
    tangent, stats = push.apply_with_stats(*directions)
    assert stats.direct > 0
    assert stats.local_transposes == []
    assert stats.basis_rows == 0
    return tangent.numpy()


@pytest.mark.parametrize("name", CASES)
def test_fused_bilinear_and_gram_directions(name):
    fn, shapes = CASES[name]
    rng = np.random.default_rng(342)
    inputs = [view(rng, shape) for shape in shapes]
    directions = [view(rng, shape) for shape in shapes]
    tangent = direct(fn, inputs, directions)
    # The odd part of a degree-two polynomial at unit step is exactly Jv.
    plus = [x + d for x, d in zip(inputs, directions, strict=True)]
    minus = [x - d for x, d in zip(inputs, directions, strict=True)]
    expected = (fn(*plus).numpy() - fn(*minus).numpy()) / 2
    np.testing.assert_allclose(tangent, expected, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("upper", [False, True])
def test_gram_mask_and_inactive_terms(upper):
    a = Tensor.full((2, 3), np.nan, dtype="float32")
    c = Tensor.zeros((2, 2), dtype=a.dtype)
    t = np.array([[1, 3], [np.nan, 2]], dtype=np.float32)
    dc = Tensor.from_numpy(t if upper else t.T.copy())

    def update(x, y):
        return linalg.gram_update(y, x, alpha=1e-60, beta=-2, upper=upper)

    actual = direct(update, (a, c), (a, dc))
    np.testing.assert_array_equal(actual, [[-2, -6], [-6, -4]])
    actual = direct(lambda x: linalg.addmm(x, a, a.t(), alpha=0, beta=0), (c,), (dc,))
    np.testing.assert_array_equal(actual, np.zeros((2, 2)))


@pytest.mark.parametrize(
    ("side", "upper", "transpose", "unit"),
    list(product(("left", "right"), (True, False), (True, False), (True, False))),
)
def test_triangular_storage_and_solve_actions(side, upper, transpose, unit):
    triangle = np.triu if upper else np.tril
    keep = triangle(np.ones((2, 2)), int(unit) * (1 if upper else -1)) == 1
    a = np.array([[2.0, 0.25], [-1.0, 3.0]])
    da = np.array([[4.0, 1.0], [0.5, -2.0]])
    b = np.arange(6.0).reshape(2, 3)
    if side == "right":
        b = b.T.copy()
    db = b * 0.5 + 1
    m = np.where(keep, a, 0.0) + int(unit) * np.eye(2)
    dm = np.where(keep, da, 0.0)
    if transpose:
        m, dm = m.T, dm.T
    inputs = Tensor.from_numpy(np.where(keep, a, np.nan)), Tensor.from_numpy(b)
    directions = Tensor.from_numpy(np.where(keep, da, np.nan)), Tensor.from_numpy(db)
    options = {
        "upper": upper,
        "unit_diagonal": unit,
        "transpose": transpose,
        "side": side,
    }

    def solve(rhs):
        if side == "left":
            return np.linalg.solve(m, rhs)
        return np.linalg.solve(m.T, rhs.T).T

    y = solve(b)
    expected = solve(db - (dm @ y if side == "left" else y @ dm))
    actual = direct(
        lambda x, z: linalg.triangular_solve(x, z, **options), inputs, directions
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
    actual = direct(
        lambda x, z: linalg.triangular_matmul(x, z, **options), inputs, directions
    )
    expected = dm @ b + m @ db if side == "left" else b @ dm + db @ m
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("side", ["left", "right"])
def test_batch_triangular_solve_vector_and_symmetric_product(side):
    a = Tensor([[2.0, np.nan], [1.0, 3.0]], dtype="float64")
    b = Tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=a.dtype)
    # Scaling both arguments leaves the solution unchanged.
    actual = direct(
        lambda x, y: linalg.batch_triangular_solve_vector(x, y, side=side),
        (a, b),
        (a, b),
    )
    np.testing.assert_allclose(actual, np.zeros(b.shape), atol=1e-14)
    m = np.array([[2.0, 1.0], [1.0, 3.0]])
    z = b.t() if side == "left" else b
    actual = direct(
        lambda x, y: linalg.symmetric_matmul(x, y, side=side), (a, z), (a, z)
    )
    expected = m @ z.numpy() if side == "left" else z.numpy() @ m
    np.testing.assert_array_equal(actual, 2 * expected)


def test_cross_and_differentiating_the_solve_tangent():
    rng = np.random.default_rng(934)
    a, b, da, db = [rng.normal(size=s) for s in [(2, 3, 1), (3, 4)] * 2]
    actual = direct(
        lambda x, y: x.cross(y, -2),
        tuple(map(Tensor.from_numpy, (a, b))),
        tuple(map(Tensor.from_numpy, (da, db))),
    )
    np.testing.assert_allclose(
        actual, np.cross(da, b, axis=-2) + np.cross(a, db, axis=-2)
    )
    x = Tensor([[2.0]], dtype="float64")
    one = x.ones_like()

    def solve(t):
        return linalg.triangular_solve(t, one)

    first = grad(lambda t: jvp(solve, t, one)[1].sum())
    assert first(x).numpy().item() == 0.25
    assert grad(lambda t: first(t).sum())(x).numpy().item() == -0.375
    assert grad(lambda v: jvp(solve, x, v)[1].sum())(one).numpy().item() == -0.25
