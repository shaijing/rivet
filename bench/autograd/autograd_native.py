"""CPU F64 per-example gradients through IR, native code and JAX JIT.

Use a release extension and --cpu to pin all three execution paths. The
one-time lowering and compilation measurements exclude input construction.
Cache hit time covers repeated Jit.lower calls without execution. Steady
times include result creation and synchronization. JAX's first dispatch
may populate its own executable cache in addition to explicit compilation.
Process minor faults per call include the two warmups, excluding the first call.
"""

import argparse
import json
import os
import platform
import resource
from statistics import median
from time import perf_counter_ns


def once(fn):
    start = perf_counter_ns()
    result = fn()
    return result, (perf_counter_ns() - start) / 1000


def steady(fn, runs, calls):
    for _ in range(2):
        fn()
    samples = []
    for _ in range(runs):
        start = perf_counter_ns()
        for _ in range(calls):
            fn()
        samples.append((perf_counter_ns() - start) / (1000 * calls))
    return median(samples)


def measure(batch, args):
    import jax
    import jax.numpy as jnp
    import numpy as np

    from rivet import Tensor
    from rivet.autograd import TensorSpec, grad, jit, make_ir, vmap

    rng = np.random.default_rng(519)
    data = rng.normal(size=(batch, args.features))
    weights = rng.normal(size=args.features)
    x, w = map(Tensor.from_numpy, (data, weights))
    jx, jw = jax.block_until_ready((jnp.asarray(data), jnp.asarray(weights)))
    expected = (2 * data * weights**2, 2 * data**2 * weights)
    callbacks = {"ir": 0, "jit": 0, "jax": 0}

    def loss(mode):
        def objective(t, p):
            callbacks[mode] += 1
            z = t * p
            return (z * z).sum()

        return objective

    def trace():
        lane = make_ir(loss("ir"), TensorSpec((args.features,)), w)
        return lane.grad().vmap(batch, in_axes=(0, None)).optimized()

    stats = {"batch": batch, "features": args.features}
    errors = {}

    def check(name, result):
        largest = 0.0
        for value, target in zip(result, expected, strict=True):
            actual = value.numpy() if isinstance(value, Tensor) else np.asarray(value)
            np.testing.assert_allclose(
                actual, target, strict=True, rtol=2e-13, atol=1e-14, err_msg=name
            )
            largest = max(largest, float(np.max(np.abs(actual - target), initial=0.0)))
        errors[name] = largest

    def sample(name, fn):
        result, stats[name + "_first_us"] = once(fn)
        check(name, result)
        del result
        before = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
        stats[name + "_median_us"] = steady(fn, args.runs, args.calls)
        faults = resource.getrusage(resource.RUSAGE_SELF).ru_minflt - before
        stats[name + "_minor_faults_per_call"] = faults / (2 + args.runs * args.calls)

    program, stats["ir_trace_us"] = once(trace)
    stats["ir_instructions"] = program.instruction_count
    sample("ir", lambda: program(x, w))
    native, stats["native_compile_us"] = once(program.compile)
    stats.update(loops=native.loop_count, scratch_bytes=native.scratch_bytes)
    sample("native", lambda: native(x, w))

    staged = jit(vmap(grad(loss("jit"), argnums=(0, 1)), in_axes=(0, None)))
    cached, stats["jit_cache_miss_us"] = once(lambda: staged.lower(x, w))
    stats.update(
        jit_loops=cached.loop_count,
        jit_instructions=cached.program.instruction_count,
        jit_scratch_bytes=cached.scratch_bytes,
    )
    stats["jit_cache_hit_us"] = steady(
        lambda: staged.lower(x, w), args.runs, args.calls
    )
    sample("jit_dispatch", lambda: staged(x, w))
    if staged.cache_size != 1 or callbacks["ir"] != 1 or callbacks["jit"] != 1:
        raise AssertionError((staged.cache_size, callbacks))

    reference = jax.jit(
        jax.vmap(jax.grad(loss("jax"), argnums=(0, 1)), in_axes=(0, None))
    )
    lowered, stats["jax_lower_us"] = once(lambda: reference.lower(jx, jw))
    compiled, stats["jax_compile_us"] = once(lowered.compile)
    sample("jax_compiled", lambda: jax.block_until_ready(compiled(jx, jw)))
    sample("jax_dispatch", lambda: jax.block_until_ready(reference(jx, jw)))
    stats.update(
        trace_callbacks=callbacks,
        max_abs=errors,
        output_bytes=sum(t.nbytes for t in expected),
    )
    print(
        json.dumps(
            {k: round(v, 3) if isinstance(v, float) else v for k, v in stats.items()}
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=int, default=128)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 32, 1024])
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--calls", type=int, default=20)
    parser.add_argument("--cpu", type=int)
    args = parser.parse_args()
    if min(args.runs, args.calls, args.features) < 1 or min(args.batches) < 0:
        parser.error(
            "positive features, runs and calls, and nonnegative batch sizes required"
        )
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    for name in ("RAYON_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    import jax
    import jaxlib

    jax.config.update("jax_platforms", "cpu")
    jax.config.update("jax_enable_x64", True)
    print(
        json.dumps(
            {
                "python": platform.python_version(),
                "jax": jax.__version__,
                "jaxlib": jaxlib.__version__,
                "dtype": "float64",
                "seed": 519,
                "cpu": args.cpu,
                "runs": args.runs,
                "calls": args.calls,
                "rayon": os.environ["RAYON_NUM_THREADS"],
                "openblas": os.environ["OPENBLAS_NUM_THREADS"],
                "malloc_trim_threshold": os.getenv("MALLOC_TRIM_THRESHOLD_"),
                "malloc_mmap_threshold": os.getenv("MALLOC_MMAP_THRESHOLD_"),
            }
        ),
        flush=True,
    )
    for batch in args.batches:
        measure(batch, args)


if __name__ == "__main__":
    main()
