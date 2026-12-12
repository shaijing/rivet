"""Measure a reusable CPU pullback under different graph worker counts.

Use a release build. The dense elementwise workload avoids BLAS and nested
kernel parallelism. Each configuration runs in a fresh process. Timing
excludes tracing, worker-pool initialization, warm-up, and correctness checks.
"""

import argparse
import os
import statistics
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path


def memory():
    fields = {
        line.split(":")[0]: int(line.split()[1])
        for line in Path("/proc/self/status").read_text().splitlines()
        if line.startswith(("VmRSS:", "VmHWM:"))
    }
    return fields["VmRSS"], fields["VmHWM"]


def workload(args):
    from rivet import Tensor
    from rivet.autograd import vjp

    width = 16 if args.case == "tiny" else args.width
    inputs = tuple(
        Tensor.full((width,), 0.1 + i * 0.01, dtype=args.dtype)
        for i in range(args.fanout if args.case == "independent" else 1)
    )

    def branch(z, k, depth):
        z = z + (k + 1) * 0.01
        for _ in range(depth):
            z = z.sin()
        return z.sum()

    def model(*xs):
        if args.case == "deep":
            return branch(xs[0], 0, args.fanout * args.depth)
        if args.case == "independent":
            return tuple(branch(x, i, args.depth) for i, x in enumerate(xs))
        shared = xs[0].sin()
        return tuple(branch(shared, i, args.depth) for i in range(args.fanout))

    _, pb = vjp(model, *inputs)
    if args.case == "deep":
        return pb.apply_scalar
    seeds = tuple(Tensor(1.0 + i * 0.001, dtype=args.dtype) for i in range(args.fanout))
    return lambda: pb(seeds)


def measure(args):
    if args.cpus:
        os.sched_setaffinity(0, set(args.cpus))
    import numpy as np

    pull = workload(args)

    def as_tuple(result):
        return result if isinstance(result, tuple) else (result,)

    expected = as_tuple(pull())
    before, old_peak = memory()
    if args.count:
        from rivet.autograd import parallel_backward

        context = parallel_backward(args.count, deterministic=args.deterministic)
    else:
        context = nullcontext()
    samples = []
    with context:
        pull()
        for _ in range(args.runs):
            start = time.perf_counter_ns()
            for _ in range(args.calls):
                pull()
            samples.append((time.perf_counter_ns() - start) / 1e3 / args.calls)
        held, peak = memory()
    released, _ = memory()
    # Verify separately so conversion and NumPy assertion scratch do not affect VmHWM.
    with (
        parallel_backward(args.count, deterministic=args.deterministic)
        if args.count
        else nullcontext()
    ):
        result = as_tuple(pull())
        assert len(result) == len(expected)
        for got, want in zip(result, expected, strict=True):
            if args.deterministic or args.count <= 1:
                np.testing.assert_array_equal(got.numpy(), want.numpy())
            else:
                tol = 2e-6 if args.dtype == "float32" else 1e-13
                np.testing.assert_allclose(
                    got.numpy(), want.numpy(), rtol=tol, atol=tol
                )
        del result

    print(
        args.case,
        args.count or "serial",
        f"{statistics.median(samples):.3f}",
        before,
        held,
        peak - old_peak,
        released,
        *[round(t, 3) for t in samples],
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--calls", type=int, default=3)
    parser.add_argument("--width", type=int, default=32768)
    parser.add_argument("--fanout", type=int, default=16)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--cpus", type=int, nargs="+")
    parser.add_argument(
        "--deterministic", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=["shared", "independent", "tiny", "deep"],
        default=["shared", "independent", "tiny", "deep"],
    )
    parser.add_argument(
        "--serial-only",
        action="store_true",
        help="measure the serial path on older revisions",
    )
    parser.add_argument("--case", help=argparse.SUPPRESS)
    parser.add_argument("--count", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (
        min(args.width, args.depth, args.fanout, args.runs, args.calls, *args.workers)
        < 1
    ):
        parser.error("all sizes and worker counts must be positive")
    if args.case:
        measure(args)
        return
    env = {
        **os.environ,
        "RAYON_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    print(
        args, "RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1", flush=True
    )
    print(
        "graph workers median_us rss_before_kib rss_in_scope_kib peak_growth_kib rss_after_kib samples_us",
        flush=True,
    )
    for case in args.cases:
        for count in [0] if args.serial_only else [0, *args.workers]:
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    *sys.argv[1:],
                    "--case",
                    case,
                    "--count",
                    str(count),
                ],
                check=True,
                env=env,
            )


if __name__ == "__main__":
    main()
