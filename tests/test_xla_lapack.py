"""CPU and CUDA custom calls and differentiable matrix factorizations."""

import numpy as np
import pytest

import rivet as rv

pytestmark = pytest.mark.skipif(not hasattr(rv, "XlaClient"), reason="requires xla")
ROUTINES = {
    "cholesky": None,
    "lu": "getrf",
    "qr": "geqrf",
    "svd": "gesvd",
    "eigh": "syev",
}


@pytest.fixture(params=["cpu", "cuda"])
def tensor(request):
    if request.param == "cuda" and not rv.XlaClient.cuda_device_count():
        pytest.skip("requires CUDA PJRT")
    device = "cpu" if request.param == "cpu" else "cuda:0"
    return lambda a: rv.Tensor.from_numpy(np.ascontiguousarray(a)).to_device(device)


def factors(x, op):
    y = getattr(x, op)()
    return (y,) if op == "cholesky" else y


@pytest.mark.parametrize("op", ROUTINES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_factorization(op, dtype, tensor):
    def f(x):
        return factors(x, op)

    compiled = rv.jit(f)
    for m, n in [(3, 3), (4, 2), (2, 4), (0, 3), (3, 0), (0, 0)]:
        if m != n and op in ("eigh", "cholesky"):
            continue
        a = np.random.default_rng(1).normal(size=(m, n))
        if m == n:
            a = a @ a.T + np.eye(m)
        a = a.astype(dtype)
        x = tensor(a)
        ir = rv.make_ir(f, x)
        for target in ("cpu", "cuda"):
            text = ir.stablehlo_ir(target=target)
            if op == "cholesky":
                assert "custom_call" not in text
                if n:
                    assert "stablehlo.cholesky" in text
                    assert "stablehlo.cholesky" in ir.stablehlo_ir()
            else:
                assert f"rivet_{target}_{ROUTINES[op]}_v1" in text
        for ys in (f(x), compiled(x)):
            assert all(t.device == x.device for t in ys)
            out = [t.cpu().numpy() for t in ys]
            if op == "lu":
                p, l, u = out
                np.testing.assert_array_equal(p @ p.T, np.eye(m))
                np.testing.assert_array_equal(np.diag(l), np.ones(min(m, n)))
                np.testing.assert_array_equal(np.triu(l, 1), 0)
                np.testing.assert_array_equal(np.tril(u, -1), 0)
                actual = p @ l @ u
            elif op == "cholesky":
                actual = out[0] @ out[0].T
            elif op == "qr":
                actual = out[0] @ out[1]
            elif op == "svd":
                actual = (out[0] * out[1]) @ out[2]
            else:
                actual = (out[1] * out[0]) @ out[1].T
            np.testing.assert_allclose(actual, a, rtol=2e-5, atol=2e-6)
        np.testing.assert_array_equal(x.cpu().numpy(), a)


@pytest.mark.parametrize("op", ROUTINES)
def test_factor_derivatives(op, tensor):
    rng = np.random.default_rng(4)
    shapes = [(3, 3)] if op in ("eigh", "cholesky") else [(3, 3), (4, 2), (2, 4)]
    for m, n in shapes:
        a = rng.normal(size=(m, n))
        if m == n:
            a = a @ a.T + np.eye(m)
        d = rng.normal(size=a.shape)
        weights = [rng.normal(size=t.shape) for t in factors(tensor(a), op)]
        seeds = [tensor(w) for w in weights]

        def scalar(x, seeds=seeds):
            terms = [(t * w).sum() for t, w in zip(factors(x, op), seeds)]
            return sum(terms[1:], terms[0])

        # GPU decompositions may use opposite signs for individual vectors.
        # Finite differences must follow the same local branch as the primal.
        oracle = rv.Tensor.from_numpy if seeds[0].device == "cpu" else tensor

        def reference(x, weights=weights, oracle=oracle):
            return sum(
                (t.cpu().numpy() * w).sum()
                for t, w in zip(factors(oracle(x), op), weights)
            )

        @rv.jit
        def derivatives(x, v):
            _, j = rv.jvp(scalar, x, v)
            _, pull = rv.vjp(scalar, x)
            _, series = rv.jet(scalar, x, [v, None])
            seed = j.ones_like()
            _, hv = rv.jvp(lambda arg: rv.vjp(scalar, arg)[1](seed), x, v)
            return j, pull(seed), *series, (hv * v).sum()

        x, v = tensor(a), tensor(d)
        j, g, first, second, curvature = derivatives(x, v)
        np.testing.assert_allclose(
            curvature.cpu().item(), second.cpu().item(), atol=1e-8
        )
        h = 1e-4
        plus, minus = reference(a + h * d), reference(a - h * d)
        expected = (plus - minus) / (2 * h)
        np.testing.assert_allclose(j.cpu().item(), expected, rtol=2e-5, atol=1e-6)
        np.testing.assert_allclose(first.cpu().item(), j.cpu().item(), atol=1e-9)
        np.testing.assert_allclose(
            (g.cpu().numpy() * d).sum(), j.cpu().item(), atol=1e-9
        )
        np.testing.assert_allclose(
            second.cpu().item(),
            (plus + minus - 2 * reference(a)) / h**2,
            rtol=2e-4,
            atol=1e-5,
        )


@pytest.mark.parametrize("op", ROUTINES)
def test_nested_transforms(op, tensor):
    x = tensor(np.array([[4.0, 1.0], [1.0, 2.0]]))
    d = tensor(np.array([[0.1, 0.5], [0.4, -0.2]]))

    def loss(a):
        terms = [t.sum() for t in factors(a, op)]
        return sum(terms[1:], terms[0])

    # Exercise JIT inside each transform as well as the outer compiled graph.
    compiled = rv.jit(loss)
    y = compiled(x)
    _, j = rv.jvp(compiled, x, d)
    _, pull = rv.vjp(compiled, x)
    g = pull(y.ones_like())
    first = rv.jet(compiled, x, [d])[1][0]
    np.testing.assert_allclose(first.cpu().item(), j.cpu().item(), atol=1e-9)
    np.testing.assert_allclose((g * d).sum().cpu().item(), j.cpu().item(), atol=1e-9)

    @rv.jit
    def third(a, v):
        def grad(z):
            value, pull = rv.vjp(loss, z)
            return pull(value.ones_like())

        def curvature(z):
            return (rv.jvp(grad, z, v)[1] * v).sum()

        nested = rv.jet(curvature, a, [v])[1][0]
        direct = rv.jet(loss, a, [v, None, None])[1][2]
        return nested, direct

    nested, direct = third(x, d)
    np.testing.assert_allclose(nested.cpu().item(), direct.cpu().item(), atol=1e-9)


def test_cholesky_failure(tensor):
    x = tensor(np.array([[1.0, 0.0], [2.0, 1.0]]))
    with pytest.raises(RuntimeError, match="positive definite"):
        x.cholesky().block_until_ready()


def test_checked_solve_and_cholesky(tensor):
    def solve(a, b):
        return rv.linalg.triangular_solve(a, b), a.cholesky()

    valid = tensor(np.eye(2))
    singular = tensor(np.diag([1.0, 0.0]))
    indefinite = tensor(np.diag([1.0, -1.0]))
    client = rv.XlaClient.cpu() if valid.device == "cpu" else rv.XlaClient.cuda(0)
    text = rv.make_ir(solve, [valid, valid]).stablehlo_ir()
    assert "custom_call" not in text
    assert "stablehlo.triangular_solve" in text
    assert "stablehlo.cholesky" in text
    assert "@rivet_checked_v1" in text
    # Both checks fail on the singular input. Report the first in graph order.
    portable = client.compile_stablehlo(text)

    def run_portable(a, b):
        return portable(a.cpu(), b.cpu())

    for f in (solve, rv.jit(solve), run_portable):
        with pytest.raises((ValueError, RuntimeError), match="zero diagonal"):
            f(singular, valid)
        with pytest.raises(RuntimeError, match="positive definite"):
            f(indefinite, valid)
        result, factor = f(valid, valid)
        np.testing.assert_array_equal(result.cpu().numpy(), np.eye(2))
        np.testing.assert_array_equal(factor.cpu().numpy(), np.eye(2))


def test_unit_diagonal_skips_status(tensor):
    def solve(a, b):
        return rv.linalg.triangular_solve(a, b, unit_diagonal=True)

    matrix = tensor(np.array([[np.nan, np.nan], [2.0, 0.0]]))
    rhs = tensor(np.array([1.0, 4.0]))
    text = rv.make_ir(solve, [matrix, rhs]).stablehlo_ir()
    assert "@rivet_checked_v1" not in text
    np.testing.assert_array_equal(rv.jit(solve)(matrix, rhs).cpu().numpy(), [1.0, 2.0])
