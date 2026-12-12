"""Compare Jacobian axes, chunk sizes, dense Hessians and HVPs on a release build.

Each timed call evaluates a new transform at the same point. Construction
of the inputs and numerical checks are outside the timing loop.
"""

import argparse
import os
import statistics
import timeit

import numpy as np

from rivet import Tensor
from rivet.autograd import hessian, hvp, jacfwd, jacrev


def compare(args, n, m):
    rng = np.random.default_rng(458)
    a = rng.normal(size=(m, n)).astype(args.dtype) / np.sqrt(n).astype(args.dtype)
    x = rng.normal(size=n).astype(args.dtype)
    v = rng.normal(size=n).astype(args.dtype)
    matrix, point, vector = map(Tensor.from_numpy, (a, x, v))
    expected_jacobian = 2 * (a @ x)[:, None] * a
    expected_hessian = 2 * a.T @ a
    expected_hvp = expected_hessian @ v

    def mapping(t):
        return matrix.mv(t).square()

    def energy(t):
        return mapping(t).sum()

    tol = 1e-4 if args.dtype == "float32" else 1e-12

    def run(name, chunk, fn, expected):
        actual = fn().numpy()
        np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)
        samples = timeit.repeat(fn, number=args.calls, repeat=args.runs)
        us = [t * 1e6 / args.calls for t in samples]
        print(
            n,
            m,
            name,
            chunk,
            actual.nbytes,
            round(statistics.median(us), 3),
            *(round(t, 3) for t in us),
            flush=True,
        )

    for chunk in args.chunks:
        for name, transform in (("jacrev", jacrev), ("jacfwd", jacfwd)):
            jac = transform(mapping, chunk_size=chunk)
            run(name, chunk, lambda jac=jac: jac(point), expected_jacobian)
        curvature = hessian(energy, chunk_size=chunk)
        run(
            "hessian",
            chunk,
            lambda curvature=curvature: curvature(point),
            expected_hessian,
        )
    run("hvp", "-", lambda: hvp(energy, point, vector), expected_hvp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--short", type=int, default=8)
    parser.add_argument("--long", type=int, default=64)
    parser.add_argument("--chunks", type=int, nargs="+", default=[1, 16])
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--calls", type=int, default=50)
    args = parser.parse_args()
    if min(args.short, args.long, args.runs, args.calls, *args.chunks) < 1:
        parser.error("sizes, number of measurements and chunk sizes must be positive")
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    print(args, "RAYON_NUM_THREADS", os.getenv("RAYON_NUM_THREADS"))
    print("inputs outputs method chunk result_bytes median_us samples_us")
    for n, m in [
        (args.short, args.long),
        (args.short, args.short),
        (args.long, args.short),
    ]:
        compare(args, n, m)


if __name__ == "__main__":
    main()
