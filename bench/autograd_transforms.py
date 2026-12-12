"""Time graph construction, reusable pullbacks and nested reverse separately.

Use a release extension. Select the same CPU, thread count and shapes for
each checkout. The checksum is evaluated outside timed regions.
"""

import argparse
import os
import statistics
import timeit

import numpy as np

from rivet import Tensor
from rivet.autograd import grad, vjp


def workloads(x, y, g):
    def energy(t):
        return (t.sin() * y).sum()

    first = grad(energy)
    second = grad(lambda t: (first(t) * g).sum())
    yield "inference", lambda: energy(x)
    yield "build", lambda: vjp(energy, x)[0]
    yield "first", lambda: first(x)
    yield "second", lambda: second(x)
    yield (
        "mixed",
        lambda: grad(lambda a: grad(lambda z: (z.sin() * a).sum())(x).sum())(y),
    )
    for name, fn in {
        "sin": Tensor.sin,
        "exp": Tensor.exp,
        "softmax": Tensor.softmax,
        "cube": lambda t: t.powi_scalar(3),
        "power": lambda t: t**y,
        "denominator": lambda t: y / t,
    }.items():
        _, pull = vjp(fn, x)
        yield f"{name}_vjp", lambda fn=fn: vjp(fn, x)[1](g)
        yield f"{name}_reuse", lambda pull=pull: pull(g)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--rows", type=int, default=64)
    parser.add_argument("--cols", type=int, default=128)
    args = parser.parse_args()
    if min(args.rows, args.cols, args.runs) < 1:
        parser.error("positive dimensions and run count required")
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    rng = np.random.default_rng(795)
    shape = (args.rows, args.cols)
    x, y, g = (
        Tensor.from_numpy(rng.uniform(lo, hi, shape).astype(args.dtype))
        for lo, hi in [(0.5, 1.5), (1.25, 2.5), (-1.0, 1.0)]
    )
    count = max(5, min(2500, 1_000_000 // x.numpy().size))
    print(
        args, "iterations", count, "RAYON_NUM_THREADS", os.getenv("RAYON_NUM_THREADS")
    )
    print("workload median_us checksum samples_us")
    for name, target in workloads(x, y, g):
        checksum = target().numpy().sum(dtype=np.float64)
        times = timeit.repeat(target, number=count, repeat=args.runs)
        samples = [round(t * 1e6 / count, 3) for t in times]
        print(name, statistics.median(samples), checksum, *samples, flush=True)


if __name__ == "__main__":
    main()
