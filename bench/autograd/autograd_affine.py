"""Measure fused linear algebra before tracking, during VJP construction and in reverse."""

import argparse
import os
import statistics
import timeit

import numpy as np

from rivet import Tensor, linalg
from rivet.autograd import vjp


def workloads(side, batch, dtype):
    rng = np.random.default_rng(175)

    def sample(*shape):
        return Tensor.from_numpy(rng.normal(size=shape).astype(dtype))

    a, b, c = (sample(side, side) for _ in range(3))
    x, y = sample(side), sample(side)
    matrices = sample(batch, side, side)
    vectors = sample(batch, side)
    add = sample(batch, side, side)
    yield "outer", linalg.outer, (x, y)
    yield "addmv", linalg.addmv, (x, a, y)
    yield "addr", linalg.addr, (c, x, y)
    yield "addmm", linalg.addmm, (c, a, b)
    yield "batch_mv", linalg.batch_mv, (matrices, x)
    yield "batch_addmv", linalg.batch_addmv, (vectors, matrices, x)
    yield "batched_addmm", linalg.batched_addmm, (add, matrices, b)
    yield (
        "batched_reduce",
        lambda c, a, b: linalg.batched_addmm(c, a, b, reduce=True),
        (c, matrices, b),
    )
    if hasattr(linalg, "addbmm"):
        yield "addbmm", linalg.addbmm, (c, matrices, b)
        yield "baddbmm", linalg.baddbmm, (add, matrices, b)
    yield "gram", linalg.gram, (a,)
    yield "gram_update", linalg.gram_update, (c, a)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--side", type=int, default=16)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--forward-only", action="store_true")
    args = parser.parse_args()
    if min(args.side, args.batch, args.runs) < 1:
        parser.error("side, batch and runs must be positive")
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    print(args, "RAYON_NUM_THREADS", os.getenv("RAYON_NUM_THREADS"))
    print("operation forward_us build_us pullback_us")
    for name, op, inputs in workloads(args.side, args.batch, args.dtype):
        targets = [lambda op=op, xs=inputs: op(*xs)]
        if not args.forward_only:
            y, pull = vjp(op, *inputs)
            g = y.ones_like()
            targets.extend(
                [lambda op=op, xs=inputs: vjp(op, *xs), lambda pull=pull, g=g: pull(g)]
            )
        times = []
        for fn in targets:
            fn()
            samples = timeit.repeat(fn, number=256, repeat=args.runs)
            times.append(round(statistics.median(samples) * 1e6 / 256, 3))
        print(name, *times)


if __name__ == "__main__":
    main()
