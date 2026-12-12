"""Independent CPU AD checks for a rectangular map and conditioned solves.

No optional skips. --record writes measured errors, --check verifies the
fixture and budgets while permitting platform-dependent rounding.
"""

import argparse
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import jaxlib
import numpy as np

from rivet import Tensor, linalg
from rivet import autograd as ad

OUT = (
    Path(__file__).resolve().parents[1] / "docs/autograd/results/derivative_error.json"
)
SEED = 50921
CONDITIONS = (1, 16, 256)
VERSION = "0.11.2"
BUDGET = 8


def fixtures():
    rng = np.random.default_rng(SEED)

    # Integer draws and elementwise arithmetic keep the serialized fixture
    # independent of BLAS reduction order or a normal sampler's libm.
    def draw(*shape):
        return rng.integers(-2048, 2049, size=shape).astype(np.float64) / 2048

    yield "sin", draw(2, 3), draw(3), draw(2, 3), draw(3), draw(2)
    # A = U diag(1, 1/k) V.T with columns (3,4)/5 and (4,-3)/5
    # as the first columns of the two distinct orthogonal factors.
    x, e, w = draw(3, 2)
    direction = draw(2, 2)
    for k in CONDITIONS:
        a = (
            np.array([[12.0, -9.0], [16.0, -12.0]])
            + np.array([[-12.0, -16.0], [9.0, 12.0]]) / k
        ) / 25
        b = a[:, 0] * x[0] + a[:, 1] * x[1]
        yield f"solve-{k}", a, b, direction, e, w


def norm(x):
    return float(np.max(np.abs(x)))


def analytic(case, a, b, d, e, w):
    """Return value, pullback, loss HVP, directional orders 1–4, κ and FD scale."""
    if case == "sin":
        u = a @ b
        v = d @ b + a @ e
        c = d @ e
        y, r = np.sin(u), np.cos(u)
        dst = r * w
        g = y * r
        dg = (r * r - y * y) * v
        vjp = np.outer(dst, b), a.T @ dst
        hvp = np.outer(dg, b) + np.outer(g, e), d.T @ g + a.T @ dg
        series = (
            r * v,
            -y * v**2 + 2 * r * c,
            -r * v**3 - 6 * y * v * c,
            y * v**4 - 12 * r * v**2 * c - 12 * y * c**2,
        )
        return y, vjp, hvp, series, 1.0, max(1.0, norm(v), math.sqrt(norm(c)))
    # Closed two-by-two inverse. No solve, LU or autodiff in the oracle.
    (p, q), (s, t) = a
    inv = np.array([[t, -q], [-s, p]]) / (p * t - q * s)
    y = inv @ b
    dy = inv @ (e - d @ y)
    z = inv.T @ w
    g = inv.T @ y
    dg = inv.T @ (dy - d.T @ g)
    vjp = -np.outer(z, y), z
    hvp = -np.outer(dg, y) - np.outer(g, dy), dg
    series = [dy]
    response = inv @ d
    for k in range(2, 5):
        series.append(-k * (response @ series[-1]))
    inf = lambda x: float(np.linalg.norm(x, ord=np.inf))
    return y, vjp, hvp, series, inf(a) * inf(inv), max(1.0, inf(response))


def evaluate(case, dtype, arrays):
    # F32 input rounding is part of the data. Differentiate the very same
    # represented values with the closed form and with x64 JAX.
    a, b, d, e, w = (np.asarray(x, dtype=dtype).astype(np.float64) for x in arrays)
    y, vjp, hvp, series, kappa, freq = analytic(case, a, b, d, e, w)
    x, t, dx, dt, seed = (Tensor.from_numpy(v.astype(dtype)) for v in (a, b, d, e, w))
    primals, ds = (x, t), (dx, dt)
    args, vs = (jnp.asarray(a), jnp.asarray(b)), (jnp.asarray(d), jnp.asarray(e))
    op, ref = (
        (lambda a, b: (a @ b).sin(), lambda a, b: jnp.sin(a @ b))
        if case == "sin"
        else (linalg.solve, jnp.linalg.solve)
    )
    actual, jv = ad.jvp(op, primals, ds)
    _, pull = ad.vjp(op, *primals)
    jt = pull(seed)
    _, pull_ref = jax.vjp(ref, *args)
    ref_vjp = pull_ref(jnp.asarray(w))

    def loss(m, rhs):
        return op(m, rhs).square().sum() * 0.5

    def ref_loss(m, rhs):
        return jnp.square(ref(m, rhs)).sum() * 0.5

    hv = ad.hvp(loss, primals, ds)
    ref_hvp = jax.jvp(jax.grad(ref_loss, (0, 1)), args, vs)[1]
    blocks = ad.hessian(loss, (0, 1), chunk_size=2)(*primals)
    for v in (actual, jv, *jt, *hv, *blocks[0], *blocks[1]):
        if v.dtype != dtype:
            raise AssertionError(f"{case} expected {dtype}, got {v.dtype}")

    rows = []

    def check(label, order, value, expected, *, scale=None, limit=None, step=None):
        left, right = (np.asarray(t, dtype=np.float64) for t in (value, expected))
        if (
            left.shape != right.shape
            or not np.isfinite(left).all()
            or not np.isfinite(right).all()
        ):
            raise ValueError(f"{label}: shape or finiteness error: {left!r}, {right!r}")
        delta = np.abs(left - right)
        i = int(np.argmax(delta))
        error = norm(delta)
        if limit is None:
            unit = max(1.0, norm(right)) if scale is None else max(1.0, scale)
            limit = BUDGET * np.finfo(dtype).eps * (order + 1) * kappa * unit
        if not math.isfinite(limit) or limit <= 0:
            raise ValueError(f"invalid budget for {label}")
        rows.append(
            dict(
                check=label,
                order=order,
                abs_error=error,
                budget=float(limit),
                fraction=float(error / limit),
                index=list(map(int, np.unravel_index(i, left.shape))),
                actual=float(left.flat[i]),
                reference=float(right.flat[i]),
                **({"step": step} if step is not None else {}),
            )
        )

    check("value", 0, actual.numpy(), y)
    check("jax_value", 0, actual.numpy(), ref(*args))
    check("jvp", 1, jv.numpy(), series[0])
    lhs = np.vdot(jv.numpy().astype(float), w)
    rhs = sum(
        np.vdot(v.numpy().astype(float), g) for v, g in zip(jt, (d, e), strict=True)
    )
    scale = norm(series[0]) * np.abs(w).sum() + sum(
        norm(g) * np.abs(z).sum() for g, z in zip(vjp, (d, e), strict=True)
    )
    check("adjoint", 1, lhs, rhs, scale=scale)
    for i in (0, 1):
        check(f"vjp_{i}", 1, jt[i].numpy(), vjp[i])
        check(f"jax_vjp_{i}", 1, jt[i].numpy(), ref_vjp[i])
        check(f"hvp_{i}", 2, hv[i].numpy(), hvp[i])
        check(f"jax_hvp_{i}", 2, hv[i].numpy(), ref_hvp[i])
        dense = sum(
            block.numpy().astype(float).reshape(hv[i].size, -1) @ delta.ravel()
            for block, delta in zip(blocks[i], (d, e), strict=True)
        )
        check(f"dense_hvp_{i}", 2, dense.reshape(hv[i].shape), hvp[i])
    check(
        "mixed_symmetry",
        2,
        blocks[0][1].numpy(),
        np.moveaxis(blocks[1][0].numpy(), 0, -1),
    )
    for k, expected in enumerate(series, 1):
        op, ref = directional(ad, op, ds), directional(jax, ref, vs)
        derivative = op(*primals)
        if derivative.dtype != dtype:
            raise AssertionError(f"D{k} dtype drift")
        check(f"direction_{k}", k, derivative.numpy(), expected)
        check(f"jax_direction_{k}", k, derivative.numpy(), ref(*args))
    if dtype == "float64":
        for power in (10, 11):
            h = 2.0 ** (-power) / freq

            def point(delta):
                m, rhs = (
                    Tensor.from_numpy(a + delta * d),
                    Tensor.from_numpy(b + delta * e),
                )
                return (
                    (m @ rhs).sin() if case == "sin" else linalg.solve(m, rhs)
                ).numpy()

            central = (point(h) - point(-h)) / (2 * h)
            # For a solve the central quotient is (I-h²B²)^-1 Dx.
            # For sin bound |y'''| by |u'|³ + 3|u'u''|.
            if case == "sin":
                slope = norm(d @ b + a @ e) + 2 * h * norm(d @ e)
                trunc = h * h * (slope**3 + 6 * slope * norm(d @ e)) / 6
            else:
                ratio = (h * freq) ** 2
                trunc = norm(series[0]) * ratio / (1 - ratio)
            margin = 32 * np.finfo(np.float64).eps * kappa * max(1.0, norm(y)) / h
            check(
                f"central_2^-{power}",
                1,
                jv.numpy(),
                central,
                limit=trunc + margin,
                step=h,
            )
    return kappa, rows


def directional(lib, fn, ds):
    return lambda *args: lib.jvp(fn, args, ds)[1]


def run():
    if (jax.__version__, jaxlib.__version__) != (VERSION, VERSION):
        raise RuntimeError(f"expected JAX and jaxlib {VERSION}")
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_platforms", "cpu")
    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise RuntimeError("expected CPU x64 reference")
    samples = {}
    failed = []
    maxima = {}
    worst_abs = {"abs_error": -1.0}
    for case, *arrays in fixtures():
        for dtype in ("float32", "float64"):
            key = f"{case}/{dtype}"
            data = {
                label: arr.astype(dtype).tolist()
                for label, arr in zip(("A", "b", "dA", "db", "w"), arrays, strict=True)
            }
            try:
                kappa, rows = evaluate(case, dtype, arrays)
            except Exception as exc:
                exc.add_note(f"{key}: {data}")
                raise
            for row in rows:
                label = row["check"]
                maxima[label] = max(maxima.get(label, 0.0), row["fraction"])
                if row["abs_error"] > worst_abs["abs_error"]:
                    worst_abs = dict(sample=key, **row)
            failed.extend(
                dict(sample=key, **row) for row in rows if row["fraction"] > 1.0
            )
            worst = [
                max((r for r in rows if r["order"] == k), key=lambda r: r["fraction"])
                for k in range(5)
            ]
            samples[key] = {
                "inputs": data,
                "conditioning": kappa,
                "checks": len(rows),
                "central": [r for r in rows if "step" in r],
                "worst_by_order": worst,
            }
    worst = max(
        (
            dict(sample=key, **row)
            for key, s in samples.items()
            for row in s["worst_by_order"]
        ),
        key=lambda r: r["fraction"],
    )
    return {
        "seed": SEED,
        "jax": VERSION,
        "jaxlib": VERSION,
        "reference": "cpu float64",
        "budget_factor": BUDGET,
        "samples": samples,
        "total": sum(s["checks"] for s in samples.values()),
        "worst": worst,
        "largest_absolute": worst_abs,
        "max_fraction_by_check": maxima,
        "failures": failed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--record", action="store_true")
    action.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    if args.record:
        OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.check:
        old = json.loads(OUT.read_text())

        def contract(r):
            return (
                r["seed"],
                r["jax"],
                r["jaxlib"],
                r["budget_factor"],
                sorted(r["max_fraction_by_check"]),
                {k: (v["inputs"], v["checks"]) for k, v in r["samples"].items()},
            )

        if old["failures"] or contract(result) != contract(old):
            raise AssertionError(
                "review the frozen inputs, budgets, and previous failures"
            )
    print(result["total"], "checks, worst", result["worst"])
    if result["failures"]:
        for failure in result["failures"]:
            print(failure, result["samples"][failure["sample"]]["inputs"])
        raise SystemExit("derivative error budget exceeded")


if __name__ == "__main__":
    main()
