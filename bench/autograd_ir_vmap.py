"""Measure whole-program vmap against an eager per-example gradient loop.

Each case runs in a fresh process. Peak RSS covers imports, inputs, tracing,
the first call and steady calls. The separate NumPy reference runs afterwards.
Add --jax for a CPU x64 JAX comparison with synchronized compiled execution.
"""

import argparse
import json
import multiprocessing
import os
import platform
import resource
import statistics
import sys
import time


def peak_kib():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss // 1024 if sys.platform == "darwin" else rss


def worker(mode, batch, features, runs, queue):
    import numpy as np

    rng = np.random.default_rng(519)
    data = rng.normal(size=(batch, features))
    weights = rng.normal(size=features)
    calls = 0
    instructions = None

    def loss(x, w):
        nonlocal calls
        calls += 1
        z = x * w
        return (z * z).sum()

    if mode == "jax":
        import jax
        import jax.numpy as jnp

        jax.config.update("jax_platforms", "cpu")
        jax.config.update("jax_enable_x64", True)
        x, w = jax.block_until_ready((jnp.asarray(data), jnp.asarray(weights)))
        start = time.perf_counter_ns()
        program = jax.jit(jax.vmap(jax.grad(loss, argnums=(0, 1)), in_axes=(0, None)))

        def evaluate():
            return jax.block_until_ready(program(x, w))

    else:
        from rivet import Tensor
        from rivet.autograd import TensorSpec, grad, make_ir

        x, w = Tensor.from_numpy(data), Tensor.from_numpy(weights)
        start = time.perf_counter_ns()
        if mode == "ir":
            lane = make_ir(loss, TensorSpec((features,)), w)
            program = lane.grad().vmap(batch, in_axes=(0, None)).optimized()
            instructions = program.instruction_count

            def evaluate():
                return program(x, w)

        else:
            derivative = grad(loss, argnums=(0, 1))

            def evaluate():
                rows = [derivative(x[i], w) for i in range(batch)]
                return tuple(
                    Tensor.stack(list(column)) for column in zip(*rows, strict=True)
                )

    setup = time.perf_counter_ns() - start
    trace_calls = calls
    start = time.perf_counter_ns()
    result = evaluate()
    cold = time.perf_counter_ns() - start
    first_calls = calls - trace_calls
    del result
    for _ in range(2):
        evaluate()
    warm_calls = calls
    samples = []
    for _ in range(runs):
        start = time.perf_counter_ns()
        result = evaluate()
        samples.append(time.perf_counter_ns() - start)
        del result
    callbacks = calls - warm_calls
    peak = peak_kib()
    if mode == "ir" and (trace_calls != 1 or first_calls or callbacks):
        raise AssertionError("unexpected retrace or per-lane callback")
    if mode == "loop" and (first_calls != batch or callbacks != runs * batch):
        raise AssertionError("expected one eager backward call per lane")
    actual = evaluate()
    expected = (2 * data * weights**2, 2 * data**2 * weights)
    worst = 0.0
    for value, reference in zip(actual, expected, strict=True):
        array = np.asarray(value) if mode == "jax" else value.numpy()
        np.testing.assert_allclose(
            array, reference, rtol=1e-12, atol=1e-13, strict=True
        )
        worst = max(worst, float(np.abs(array - reference).max()))
    queue.put(
        {
            "mode": mode,
            "batch": batch,
            "setup_us": round(setup / 1000, 3),
            "first_us": round(cold / 1000, 3),
            "median_us": round(statistics.median(samples) / 1000, 3),
            "trace_callbacks": trace_calls,
            "first_callbacks": first_calls,
            "callbacks_per_call": callbacks / runs,
            "ir_instructions_per_call": instructions,
            "peak_rss_kib": peak,
            "max_abs": worst,
        }
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=int, default=128)
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--jax", action="store_true")
    args = parser.parse_args()
    if min(args.features, args.runs) < 1:
        parser.error("--features and --runs must be positive")
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    os.environ.setdefault("RAYON_NUM_THREADS", "1")
    print(
        json.dumps(
            {
                "python": platform.python_version(),
                "cpu": args.cpu,
                "features": args.features,
                "runs": args.runs,
                "dtype": "float64",
                "RAYON_NUM_THREADS": os.environ["RAYON_NUM_THREADS"],
            }
        ),
        flush=True,
    )
    context = multiprocessing.get_context("spawn")
    modes = ["ir", "loop"]
    if args.jax:
        modes.append("jax")
    counts = set()
    for batch in (1, 32, 1024):
        for mode in modes:
            queue = context.Queue()
            proc = context.Process(
                target=worker, args=(mode, batch, args.features, args.runs, queue)
            )
            proc.start()
            proc.join()
            if proc.exitcode:
                raise SystemExit(
                    f"{mode} failed for batch {batch} with exit code {proc.exitcode}"
                )
            metrics = queue.get()
            queue.close()
            print(json.dumps(metrics), flush=True)
            if mode == "ir":
                counts.add(metrics["ir_instructions_per_call"])
    if len(counts) != 1:
        raise AssertionError(f"instruction count changed with batch size: {counts}")


if __name__ == "__main__":
    main()
