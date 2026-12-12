"""Compare retracing a JVP to repeated application of a fixed linearization."""

import argparse
import os
from statistics import median
from timeit import repeat

import numpy as np

from rivet import Tensor
from rivet.autograd import jvp, linearize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--runs", type=int, default=7)
    args = parser.parse_args()
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    rng = np.random.default_rng(324)
    for width in (16, 512, 4096):
        x = Tensor.from_numpy(rng.uniform(0.2, 0.75, size=(width,)))
        u = Tensor.from_numpy(rng.normal(size=(width,)))

        def model(t):
            for _ in range(8):
                t = (t.square() + t) * 0.4
            return t.sum()

        _, push = linearize(model, x)
        expected = jvp(model, x, u)[1].item()
        assert np.isfinite(expected) and push(u).item() == expected
        print("width", width)
        for name, run in (
            ("trace", lambda x=x: linearize(model, x)),
            ("jvp", lambda x=x, u=u: jvp(model, x, u)),
            ("reuse", lambda push=push, u=u: push(u)),
        ):
            times = repeat(run, number=100, repeat=args.runs)
            print(name, "median_us", median(times) * 1e4)


if __name__ == "__main__":
    main()
