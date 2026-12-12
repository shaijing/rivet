"""Run each CPU F64 operator and problem size in a new Linux process.

Use a Release extension. Warmups exclude the dense reference and validation
work from timings. VmHWM covers one child through its last timed application.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

CASES = (
    "gauss_newton",
    "fisher_empirical",
    "fisher_categorical",
    "sparse_jacobian",
    "sparse_hessian",
)


def memory():
    fields = {
        s.split(":")[0]: int(s.split()[1])
        for s in Path("/proc/self/status").read_text().splitlines()
        if s.startswith(("VmRSS:", "VmHWM:"))
    }
    return fields["VmRSS"], fields["VmHWM"]


def measure(args):
    import numpy as np

    from rivet import Tensor
    from rivet import autograd as ad

    mode = args.case
    n = args.sizes[0]
    rss, initial_peak = memory()
    x = Tensor.full((n,), 2.0, dtype="float64")
    d = Tensor.linspace(-1, 1, n, dtype="float64")
    calls = 0

    def residual(t):
        nonlocal calls
        calls += 1
        return t.square()

    def objective(t):
        nonlocal calls
        calls += 1
        return (t * t * t).sum()

    start = time.perf_counter_ns()
    if mode.startswith("sparse"):
        support = ad.SparsityPattern.diagonal(n)

        def apply():
            if mode == "sparse_jacobian":
                return ad.sparse_jacobian(residual, x, pattern=support)
            return ad.sparse_hessian(objective, x, pattern=support)
    else:
        if mode == "gauss_newton":
            op = ad.gauss_newton_operator(residual, x)
        else:
            op = ad.fisher_operator(residual, x, mode=mode.removeprefix("fisher_"))

        def apply():
            return op(d)

    setup = (time.perf_counter_ns() - start) / 1000
    for _ in range(2):
        apply()
    times = []
    for i in range(args.runs):
        start = time.perf_counter_ns()
        result = apply()
        times.append((time.perf_counter_ns() - start) / 1000)
        if i < args.runs - 1:
            del result
    after, peak = memory()
    direction = d.numpy()
    row = {
        "case": mode,
        "n": n,
        "setup_us": round(setup, 3),
        "median_us": round(statistics.median(times), 3),
        "initial_rss_kib": rss,
        "peak_rss_kib": peak,
        "peak_growth_kib": peak - initial_peak,
        "after_rss_kib": after,
        "dense_bytes": n * n * 8,
        "callback_calls": calls,
        "runs": args.runs,
    }
    if mode.startswith("sparse"):
        diagonal = 4.0 if mode == "sparse_jacobian" else 12.0
        assert result.nnz == n and result.sweeps == 3
        assert calls == args.runs + 2
        row.update(nnz=result.nnz, sweeps=result.sweeps, colors=result.pattern.colors)
        actual = result.matvec(d).numpy()
        expected = diagonal * direction
        if n <= 64:
            np.testing.assert_array_equal(
                result.to_dense().numpy(), np.eye(n) * diagonal
            )
    else:
        assert calls == 1
        actual = result.numpy()
        if mode == "gauss_newton":
            expected = 16 * direction
        elif mode == "fisher_empirical":
            expected = 16 * direction / n
        else:
            expected = 16 * (direction - direction.mean()) / n
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-13)
    row["max_abs"] = float(np.max(np.abs(actual - expected)))
    print(json.dumps(row))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int)
    parser.add_argument(
        "--sizes", nargs="+", type=int, default=[64, 4096, 65536, 262144]
    )
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--case", choices=CASES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.sizes) < 1 or args.runs < 1:
        parser.error("sizes and runs must be positive")
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    if args.case:
        measure(args)
        return
    env = {
        **os.environ,
        "RAYON_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    for n in args.sizes:
        for mode in CASES:
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "--case",
                    mode,
                    "--sizes",
                    str(n),
                    "--runs",
                    str(args.runs),
                ],
                env=env,
                check=True,
            )


if __name__ == "__main__":
    main()
