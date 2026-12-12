"""Synchronized CPU F64 directional derivatives of sum(x**4), in fresh processes."""

import argparse
import json
import math
import multiprocessing as mp
import os
import resource
import statistics
from time import perf_counter_ns


def measure(config):
    backend, batch, order, directions, runs = config
    import numpy as np

    rng = np.random.default_rng(2702)
    a = rng.uniform(-0.75, 0.75, (batch, 32))
    u = rng.uniform(-1, 1, a.shape)
    v = rng.uniform(-1, 1, (directions, *a.shape))
    factor = math.perm(4, order)
    reference = factor * (a ** (4 - order) * u ** (order - 1) * v).sum(axis=(1, 2))
    info = {}
    if backend == "rivet":
        import rivet.autograd as ad
        from rivet import Tensor

        x, fixed, seeds = map(Tensor.from_numpy, (a, u, v))

        def nest(f, direction):
            return lambda t: ad.jvp(f, t, direction)[1]

        def run(x, seeds):
            _, push = ad.linearize(model, x)
            if push.batch_restriction is not None:
                raise RuntimeError(push.batch_restriction)
            linear = push.verified()
            y, stats = linear.batched_with_stats(seeds, chunk_size=16)
            info.update(
                residual_bytes=linear.residual_bytes,
                chunks=stats.chunks,
                lanes=stats.lanes,
            )
            if stats.lanes != directions:
                raise RuntimeError("unexpected lane count")
            return y
    else:
        import jax

        jax.config.update("jax_enable_x64", True)
        x, fixed, seeds = jax.block_until_ready(tuple(map(jax.device_put, (a, u, v))))

        def nest(f, direction):
            return lambda t: jax.jvp(f, (t,), (direction,))[1]

        def evaluate(x, direction, seeds):
            _, push = jax.linearize(build(direction), x)
            return jax.vmap(push)(seeds)

        compiled = jax.jit(evaluate)

        def run(x, seeds):
            return compiled(x, fixed, seeds).block_until_ready()

    def quartic(t):
        return (t * t * t * t).sum()

    def build(direction):
        model = quartic
        for _ in range(order - 1):
            model = nest(model, direction)
        return model

    if backend == "rivet":
        model = build(fixed)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    samples = []
    for i in range(runs + 3):
        start = perf_counter_ns()
        y = run(x, seeds)
        samples.append((perf_counter_ns() - start) / 1000)
        if i in (0, runs + 2):
            value = y.numpy() if backend == "rivet" else np.asarray(y)
            np.testing.assert_allclose(value, reference, rtol=2e-11, atol=2e-10)
    return dict(
        backend=backend,
        batch=batch,
        order=order,
        directions=directions,
        runs=runs,
        cold_us=samples[0],
        median_us=statistics.median(samples[3:]),
        before_kib=rss,
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        max_abs=float(np.max(np.abs(value - reference))),
        **info,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--runs", type=int, default=15)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("runs must be positive")
    os.sched_setaffinity(0, {args.cpu})
    os.environ.update(
        JAX_PLATFORMS="cpu",
        RAYON_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    cases = [(b, o, 8) for b in (1, 32, 1024) for o in (1, 2, 3, 4)]
    cases.extend((32, 2, n) for n in (1, 32))
    with mp.get_context("spawn").Pool(1, maxtasksperchild=1) as pool:
        for case in cases:
            for backend in ("rivet", "jax"):
                print(
                    json.dumps(pool.apply(measure, ((backend, *case, args.runs),))),
                    flush=True,
                )
