"""Compare four CPU float64 batch transforms with explicit loops and JAX.

Each measurement uses a fresh process. Peak RSS includes imports, inputs,
setup, first call and steady runs. Times exclude NumPy result conversion.
A lane callback counts actual Python mul/sum expressions, including during
tracing. SSA instruction counts cover the entire interpreted derivative.
Internal eager and XLA operator dispatch counts are unavailable (null).

Run with JAX installed and JAX_PLATFORMS=cpu. For a smoke test use
--batches 1 --runs 1. Output is JSON Lines.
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

import numpy as np

CASES = ("nested_vmap", "vmap_grad", "grad_sum_vmap", "vmap_hessian")
MODES = ("loop", "eager", "ssa", "jax")


class Loss:
    """One shared objective across all implementations and reductions."""

    def __init__(self):
        self.callbacks = 0
        self.ops = 0

    def __call__(self, x, w):
        self.callbacks += 1
        product = x * w
        self.ops += 1
        score = product.sum()
        self.ops += 1
        result = score * score
        self.ops += 1
        return result

    def counts(self):
        return self.callbacks, self.ops


def ssa_hessian(ad, tensor, loss, x, w):
    # Assemble Hessian columns by batching the JVP of the gradient.
    # Then batch over examples and prune the unused gradient result.
    width = w.shape[0]
    push = ad.make_ir(ad.grad(loss, 1), x[0], w).jvp()
    columns = push.vmap(width, in_axes=(None, None, None, 0), out_axes=(None, 1))
    batch = columns.vmap(x.shape[0], in_axes=(0, None, None, None), out_axes=(0, 0))
    zero = tensor.from_numpy(np.zeros(width))
    basis = tensor.from_numpy(np.eye(width))
    return ad.make_ir(lambda a, b: batch(a, b, zero, basis)[1], x, w).pruned()


def build(ad, tensor, mode, case, loss, x, w):
    def mapped(f):
        if mode == "loop":
            return lambda a, b: tensor.stack([f(row, b) for row in a])
        return ad.vmap(f, in_axes=(0, None))

    if case == "nested_vmap":
        fn = mapped(mapped(loss))
    elif case == "vmap_grad":
        fn = mapped(ad.grad(loss, 1))
    elif case == "grad_sum_vmap":
        each = mapped(loss)
        fn = ad.grad(lambda a, b: each(a, b).sum(), 1)
    else:
        if mode == "ssa":
            return ssa_hessian(ad, tensor, loss, x, w)
        fn = mapped(ad.hessian(loss, 1))

    if mode == "ssa":
        return ad.make_ir(fn, x, w).pruned()
    if mode == "jax":
        return ad.jit(fn)
    return fn


def measure(job):
    mode, case, batch, width, runs = job
    rng = np.random.default_rng(519)
    shape = (batch, 2, width) if case == "nested_vmap" else (batch, width)
    data, weights = rng.normal(size=shape), rng.normal(size=width)
    if mode == "jax":
        import jax as ad

        ad.config.update("jax_platforms", "cpu")
        ad.config.update("jax_enable_x64", True)
        tensor = None
        x, w = ad.block_until_ready((ad.numpy.asarray(data), ad.numpy.asarray(weights)))
    else:
        from rivet import Tensor as tensor
        from rivet import autograd as ad

        x, w = tensor.from_numpy(data), tensor.from_numpy(weights)

    loss = Loss()
    start = time.perf_counter_ns()
    program = build(ad, tensor, mode, case, loss, x, w)
    setup_us = (time.perf_counter_ns() - start) / 1000
    setup_calls, setup_ops = loss.counts()

    def evaluate():
        result = program(x, w)
        return result.block_until_ready() if mode == "jax" else result

    start = time.perf_counter_ns()
    result = evaluate()
    first_us = (time.perf_counter_ns() - start) / 1000
    calls, ops = loss.counts()
    del result
    timings = []
    for i in range(runs):
        start = time.perf_counter_ns()
        result = evaluate()
        timings.append((time.perf_counter_ns() - start) / 1000)
        if i + 1 < runs:
            del result
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        peak //= 1024
    if mode in ("ssa", "jax") and (calls != 1 or loss.callbacks != 1):
        raise AssertionError((mode, case, batch, calls, loss.callbacks))
    sample = {
        "case": case,
        "mode": mode,
        "batch": batch,
        "setup_us": round(setup_us, 3),
        "first_us": round(first_us, 3),
        "median_us": round(statistics.median(timings), 3),
        "peak_rss_kib": peak,
        "setup_callbacks": setup_calls,
        "first_callbacks": calls - setup_calls,
        "callbacks_per_call": (loss.callbacks - calls) / runs,
        "setup_lane_ops": setup_ops,
        "first_lane_ops": ops - setup_ops,
        "lane_ops_per_call": (loss.ops - ops) / runs,
        "ssa_instructions_per_call": program.instruction_count
        if mode == "ssa"
        else None,
    }
    if mode == "jax":
        sample["jax_version"] = ad.__version__
    return sample, np.asarray(result) if mode == "jax" else result.numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 32, 1024])
    parser.add_argument("--features", type=int, default=4)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    if min(*args.batches, args.features, args.runs) <= 0:
        parser.error("sizes and runs must be positive")
    os.environ.setdefault("RAYON_NUM_THREADS", "1")
    print(
        json.dumps(
            dict(
                vars(args),
                python=platform.python_version(),
                rayon_threads=os.environ["RAYON_NUM_THREADS"],
            )
        ),
        flush=True,
    )
    context = multiprocessing.get_context("spawn")
    with context.Pool(processes=1, maxtasksperchild=1) as pool:
        for batch in args.batches:
            sums = {}
            for case in CASES:
                results = {}
                for mode in MODES:
                    row, value = pool.apply(
                        measure, ((mode, case, batch, args.features, args.runs),)
                    )
                    results[mode] = value
                    if case == "vmap_grad":
                        sums[mode] = value.sum(axis=0)
                    if case == "grad_sum_vmap":
                        check(value, sums[mode])
                    check(value, results["loop"])
                    print(json.dumps(row), flush=True)
                for value in results.values():
                    check(value, results["jax"])


def check(actual, reference):
    assert actual.dtype == reference.dtype == np.float64
    np.testing.assert_allclose(actual, reference, rtol=1e-11, atol=1e-11, strict=True)


if __name__ == "__main__":
    main()
