"""Analytic checks of nonterminal norm, normalize and cosine derivatives."""

import math

import pytest

from rivet import Tensor
from rivet.autograd import grad, jvp, vjp


def pair(t):
    return Tensor.stack([t, Tensor(1.0, dtype=t.dtype)])


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("p", [0.5, 1.0, 1.5, 2.0, 3.5, 4.0])
def test_lp_third_and_mixed_forward(dtype, p):
    one = Tensor(1.0, dtype=dtype)
    tol = 2e-6 if dtype == "float32" else 2e-12

    def third(q):
        # d^3/dt^3 (1+t^p)^q at 1
        r = q - 1
        return (
            q
            * p
            * 2 ** (q - 3)
            * (4 * (p - 1) * (p - 2) + 6 * r * p * (p - 1) + r * (r - 1) * p**2)
        )

    def norm(t):
        return pair(t).vector_norm(p=p)

    def normalized(t):
        return pair(t).normalize(p=p, eps=0)[1]

    for fn, q in ((norm, 1 / p), (normalized, -1 / p)):
        d2 = grad(grad(fn))
        for value in (grad(d2)(one), jvp(d2, one, one)[1]):
            assert value.dtype == dtype
            assert value.item() == pytest.approx(third(q), rel=tol, abs=tol)


def test_zero_components_and_fixed_branches():
    zero = Tensor(0.0, dtype="float64")
    for fn, n, expected in (
        (lambda t: pair(t).norm(), 6, 45),
        (lambda t: pair(t).vector_norm(p=4, keepdim=True).sum(), 4, 6),
        (lambda t: pair(t).normalize(p=4, eps=0)[1], 4, -6),
        (lambda t: pair(t).normalize(eps=2)[1], 4, 0),
        (lambda t: pair(t).vector_norm(p=0), 3, 0),
        (lambda t: t.unsqueeze(0).normalize(eps=0).sum(), 3, 0),
    ):
        for _ in range(n):
            fn = grad(fn)
        assert fn(zero).item() == pytest.approx(expected, abs=1e-13)

    one = zero.ones_like()

    def seeded(s):
        return grad(grad(lambda t: pair(t).vector_norm(p=1e20) * s))(one)

    assert grad(seeded)(one).item() == 2.5e19

    def tied(t):
        return pair(t).normalize(p=math.inf, eps=0)[1]

    assert grad(grad(grad(tied)))(zero.ones_like()).item() == -0.75


def test_cosine_broadcast_noncontiguous_rows_and_seed():
    zero = Tensor(0.0, dtype="float64")

    def cosine(a, b):
        # Two copies of (a+b) / sqrt((1+a^2)(1+b^2)).
        left = Tensor.stack([pair(a), pair(a)]).t()
        right = Tensor.stack([b.ones_like(), b]).unsqueeze(1)
        return left.cosine_similarity(right, dim=0, eps=0).sum()

    for i, j, k in ((0, 0, 1), (0, 1, 0), (1, 0, 0)):
        assert grad(grad(grad(cosine, i), j), k)(zero, zero).item() == -2

    def pull(t, seed):
        return vjp(Tensor.norm, pair(t))[1](seed)[0]

    for i, j in ((0, 1), (1, 0)):
        assert grad(grad(pull, i), j)(zero, zero).item() == 1
