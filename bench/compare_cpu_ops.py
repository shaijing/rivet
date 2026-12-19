"""Compare CPU eager ops across native kernels or JAX and Rivet XLA dispatch modes.

Build with maturin develop --release -j 12 --features xla,bench-internals
Run with .venv/bin/python bench/compare_cpu_ops.py --threads 1

For JAX vs Rivet XLA build with --features xla and run
.venv/bin/python bench/compare_cpu_ops.py --dispatch-only --threads 1
Add --jit to compile each entire expression with explicit tensor inputs.
Each framework and dispatch mode gets a separate process. Depth 1 waits on
each output. Higher depths keep independent outputs alive and wait for the
whole group. Report median microseconds per expression, including the wait.

The default comparison uses Rust gemm, CBLAS, the single-threaded scalar
fallback and Rivet XLA CPU in both dispatch modes. Scalar/default measures
speedup relative to the fallback. Controls without @ measure other ops.
Large K can make scalar runs slow.

linear = A @ B + bias. full = tanh(linear). tail uses a precomputed A @ B.
Sweep K at fixed M,N to vary only the matrix product workload. Timings include
Python dispatch and completion, excluding compilation and transfers.
"""

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

from compare_matmul import backend, shape

DEFAULT_SHAPES = ("16", "64", "256x32x256", "256", "256x512x256")


def measure(op, wait, options, depth=1):
    def sample(count):
        start = time.perf_counter_ns()
        if depth == 1:
            for _ in range(count):
                result = op()
                if wait:
                    if options.dispatch_only:
                        result.block_until_ready()
                    else:
                        wait((result,))
                del result
        else:
            for _ in range(count):
                outputs = [op() for _ in range(depth)]
                wait(outputs)
                del outputs
        return (time.perf_counter_ns() - start) / 1000

    count = 1
    while (elapsed := sample(count)) < 10_000:
        count *= 2
    count = max(1, round(count * options.sample_ms * 1000 / elapsed))
    return statistics.median(
        sample(count) / (count * depth) for _ in range(options.repeats)
    )


def benchmark_shape(dims, upload, wait, download, options):
    import numpy as np

    m, k, n = dims
    rng = np.random.default_rng(42)

    def rand(*dims):
        return rng.integers(-8, 9, dims, dtype=np.int16).astype(np.float32) / 16

    bias = rand(n)
    lhs = rand(m, k)
    rhs = rand(k, n) / float(2 ** (k.bit_length() // 2))
    product = lhs @ rhs
    preactivation = product + bias
    a, b, p, c, z = map(upload, (lhs, rhs, product, bias, preactivation))
    if wait:
        for tensor in (a, b, p, c, z):
            wait((tensor,))

    if options.worker.startswith("jax"):
        import jax.numpy as jnp

        square, tanh = jnp.square, jnp.tanh
    else:
        square, tanh = type(p).square, type(p).tanh

    expected = np.tanh(preactivation)
    cases = {
        "matmul": (lambda: a @ b, product),
        "linear": (lambda: a @ b + c, preactivation),
        "add_bias": (lambda: p + c, preactivation),
        "square": (lambda: square(p), np.square(product)),
        "tanh": (lambda: tanh(z), expected),
        "mean_last": (lambda: p.mean(-1), product.mean(-1)),
        "tail": (lambda: tanh(p + c), expected),
        "full": (lambda: tanh(a @ b + c), expected),
    }
    if options.jit:
        from functools import partial

        if options.worker.startswith("jax"):
            from jax import jit
        else:
            from rivet import XlaClient

            jit = XlaClient.cpu().jit

        # Every operand stays dynamic. Closing over device values would let
        # XLA constant-fold the expression and distort the comparison.
        programs = {
            "matmul": (lambda x, y: x @ y, (a, b)),
            "linear": (lambda x, y, bias: x @ y + bias, (a, b, c)),
            "add_bias": (lambda x, bias: x + bias, (p, c)),
            "square": (lambda x: square(x), (p,)),
            "tanh": (lambda x: tanh(x), (z,)),
            "mean_last": (lambda x: x.mean(-1), (p,)),
            "tail": (lambda x, bias: tanh(x + bias), (p, c)),
            "full": (lambda x, y, bias: tanh(x @ y + bias), (a, b, c)),
        }
        cases = {
            name: (partial(jit(fn), *args), cases[name][1])
            for name, (fn, args) in programs.items()
        }
        cases["muladd"] = (
            partial(jit(lambda x: x * x + x), p),
            product * product + product,
        )
        cases["muladd2"] = (
            partial(jit(lambda x, y: x * y + x), p, z),
            product * preactivation + product,
        )
    times = {}
    for name, (op, reference) in cases.items():
        # First call also warms the XLA executable cache.
        actual = download(op())
        np.testing.assert_allclose(
            actual, reference, rtol=1e-5, atol=1e-6, strict=True, err_msg=name
        )
        if options.dispatch_only:
            times[name] = [measure(op, wait, options, d) for d in options.depths]
        else:
            times[name] = measure(op, wait, options)
    return times


def worker(options):
    if options.worker.startswith("jax"):
        os.environ["JAX_PLATFORMS"] = "cpu"
        import jax

        jax.config.update("jax_cpu_enable_async_dispatch", options.worker == "jax")
        name = "jax_cpu"
    elif options.worker.startswith("xla"):
        import rivet as rv

        rv.XlaClient.set_cpu_async_dispatch(options.worker == "xla")
        name = "rivet_xla_cpu"
    else:
        name = "rivet_native_cpu"
    upload, wait, download, version = backend(name, options.threads)
    if name == "rivet_xla_cpu" and options.dispatch_only:
        # Match jax.block_until_ready without draining unrelated launches.
        wait = rv.block_until_ready
    if name == "rivet_native_cpu":
        from rivet import _rivet

        if not hasattr(_rivet, "_bench_set_matmul_kernel"):
            raise RuntimeError(
                "Rebuild with maturin develop --release -j 12 --features xla,bench-internals"
            )
        _rivet._bench_set_matmul_kernel(options.worker)
        if options.worker == "blas":
            from rivet import linalg

            model, threads = linalg.openblas_info()
            print(f"OpenBLAS {model} | configured threads={threads}", file=sys.stderr)
    if options.dispatch_only:
        print(f"{options.worker} {version}", file=sys.stderr)
    return [
        benchmark_shape(dims, upload, wait, download, options)
        for dims in options.shapes
    ]


def compare_dispatch(opt, run):
    kind = "jit" if opt.jit else "eager"
    print(f"f32 {kind} | CPU budget={opt.threads} | median of {opt.repeats} | us/op")
    modes = ("jax", "jax_sync", "xla", "xla_sync")
    results = [run(mode) for mode in modes]
    rows = []
    print(
        f"{'MxKxN':18} {'op':10} {'depth':>5} {'JAX async':>11} {'JAX sync':>11} {'Rivet async':>12} {'Rivet sync':>11}"
    )
    for dims, *cases in zip(opt.shapes, *results, strict=True):
        label = "x".join(map(str, dims))
        for op in cases[0]:
            for i, depth in enumerate(opt.depths):
                ja, js, ra, rs = (case[op][i] for case in cases)
                rows.append(
                    {
                        "shape": label,
                        "op": op,
                        "execution": kind,
                        "threads": opt.threads,
                        "depth": depth,
                        "jax_async_us": ja,
                        "jax_sync_us": js,
                        "rivet_async_us": ra,
                        "rivet_sync_us": rs,
                        "async_jax_over_rivet": ja / ra,
                        "sync_jax_over_rivet": js / rs,
                    }
                )
                print(
                    f"{label:18} {op:10} {depth:5} {ja:11.2f} {js:11.2f} {ra:12.2f} {rs:11.2f}"
                )
    return rows


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--shapes", nargs="+", type=shape, default=list(map(shape, DEFAULT_SHAPES))
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="CPU budget per worker. OpenBLAS stays single-threaded.",
    )
    parser.add_argument("--sample-ms", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--csv", type=Path)
    parser.add_argument(
        "--dispatch-only",
        action="store_true",
        help="compare JAX CPU and Rivet XLA CPU in both dispatch modes",
    )
    parser.add_argument(
        "--depths",
        type=int,
        nargs="+",
        help="group sizes for --dispatch-only (default 1 16)",
    )
    parser.add_argument(
        "--worker",
        choices=("default", "blas", "scalar", "xla", "xla_sync", "jax", "jax_sync"),
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--jit", action="store_true", help="JIT each expression in --dispatch-only mode"
    )
    opt = parser.parse_args()
    if opt.jit and not opt.dispatch_only:
        parser.error("--jit requires --dispatch-only")
    if opt.depths and (not opt.dispatch_only or min(opt.depths) < 1):
        parser.error("--depths needs --dispatch-only and positive group sizes")
    opt.depths = opt.depths or [1, 16]
    if min(opt.threads, opt.sample_ms, opt.repeats) < 1:
        parser.error("threads, sample-ms and repeats must be positive")
    if any(min(dims) < 2 for dims in opt.shapes):
        parser.error("GEMM requires M, K and N >= 2 to exclude vector paths")
    if opt.worker:
        # Restrict both runtimes before importing NumPy or initializing PJRT.
        if hasattr(os, "sched_setaffinity"):
            cpus = sorted(os.sched_getaffinity(0))
            if opt.threads > len(cpus):
                parser.error(f"only {len(cpus)} CPUs available")
            os.sched_setaffinity(0, cpus[: opt.threads])
        print(json.dumps(worker(opt)))
        return

    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        env[key] = str(opt.threads)

    def run(name):
        output = subprocess.check_output(
            [sys.executable, __file__, *sys.argv[1:], "--worker", name],
            env=env,
            text=True,
        )
        return json.loads(output.strip().splitlines()[-1])

    rows = compare_dispatch(opt, run) if opt.dispatch_only else compare_native(opt, run)
    if opt.csv:
        with opt.csv.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def compare_native(opt, run):
    print(
        f"f32 eager | CPU budget={opt.threads} | median of {opt.repeats} | us/op | ratios > 1 favor native default",
        flush=True,
    )
    native, blas, scalar, xla = run("default"), run("blas"), run("scalar"), run("xla")
    sync = run("xla_sync")
    rows = []
    print(
        f"{'MxKxN':18} {'op':10} {'default':>11} {'BLAS':>11} {'scalar':>11} {'XLA async':>11} {'XLA sync':>11} {'scalar/def':>11} {'XLA/def':>10}"
    )
    for dims, default, alternate, fallback, reference, synchronous in zip(
        opt.shapes, native, blas, scalar, xla, sync, strict=True
    ):
        label = "x".join(map(str, dims))
        for op, us in default.items():
            b, s, x = alternate[op], fallback[op], reference[op]
            rows.append(
                {
                    "shape": label,
                    "op": op,
                    "threads": opt.threads,
                    "native_default_us": us,
                    "native_scalar_us": s,
                    "native_blas_us": b,
                    "xla_us": x,
                    "xla_sync_us": synchronous[op],
                    "async_over_sync": x / synchronous[op],
                    "xla_over_default": x / us,
                    "scalar_over_default": s / us,
                    "blas_over_default": b / us,
                }
            )
            print(
                f"{label:18} {op:10} {us:11.2f} {b:11.2f} {s:11.2f} {x:11.2f} {synchronous[op]:11.2f} {s / us:10.2f}x {x / us:9.2f}x"
            )
    return rows


if __name__ == "__main__":
    main()
