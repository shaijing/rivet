"""Compare shared cotangents, fresh products and repeated leaf commits."""

import argparse
import os
import statistics
import timeit

from rivet import Tensor
from rivet.autograd import vjp


def benchmark(side, dtype, runs):
    seed = Tensor.ones((side, side), dtype=dtype)
    x = seed * 2
    iterations = min(4000, max(8, 2_000_000 // (side * side)))

    def measure(label, run):
        for _ in range(5):
            run()
        times = timeit.repeat(run, number=iterations, repeat=runs)
        print(
            dtype,
            side,
            label,
            iterations,
            round(statistics.median(times) * 1e6 / iterations, 3),
        )

    # An add's two input edges share their incoming cotangent. A square
    # instead produces two fresh dense inputs to the accumulator.
    _, shared = vjp(lambda z: z + z, x)
    _, fresh = vjp(Tensor.square, x)
    measure("shared", lambda: shared(seed))
    measure("fresh", lambda: fresh(seed))
    assert shared(seed).numpy()[0, 0] == 2
    assert fresh(seed).numpy()[0, 0] == 4

    leaf = x.require_grad()
    root = leaf.square()
    root.backward(seed, retain_graph=True)
    old = leaf.grad
    measure("commit", lambda: root.backward(seed, retain_graph=True))
    assert old.numpy()[0, 0] == 4
    assert leaf.grad.numpy()[0, 0] == 4 * (6 + iterations * runs)
    assert seed.numpy()[0, 0] == 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--cpu", type=int)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("positive run count required")
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    print(args, "RAYON_NUM_THREADS", os.getenv("RAYON_NUM_THREADS"))
    print("dtype side workload iterations median_us")
    for dtype in ("float32", "float64"):
        for side in (4, 128, 512):
            benchmark(side, dtype, args.runs)


if __name__ == "__main__":
    main()
