"""Compare untracked reductions, graph construction and reusable reverse."""

import argparse
import os
import statistics
import timeit

import numpy as np

from rivet import Tensor
from rivet.autograd import vjp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    x = Tensor.from_numpy(
        np.random.default_rng(701).uniform(0.9, 1.1, (64, 128)).astype("float32")
    )
    print("operation forward_us build_us pullback_us")
    for op, f in {
        "max": lambda t: t.max(-1),
        "clamp": lambda t: t.clamp(0.95, 1.05),
        "var": lambda t: t.var(-1),
        "std": lambda t: t.std(-1),
        "prod": lambda t: t.prod(-1),
        "cumprod": lambda t: t.cumprod(-1),
        "vector_norm": lambda t: t.vector_norm(-1),
        "normalize": lambda t: t.normalize(-1),
        "topk": lambda t: t.topk(8),
        "quantile": lambda t: t.quantile(0.4),
    }.items():
        targets = [lambda f=f: f(x)]
        if x.supports_backward(op):
            y, pull = vjp(f, x)
            g = y.ones_like()
            targets.extend([lambda f=f: vjp(f, x), lambda pull=pull, g=g: pull(g)])
        times = []
        for target in targets:
            target()
            times.append(
                round(
                    statistics.median(
                        timeit.repeat(target, number=128, repeat=args.runs)
                    )
                    * 1e6
                    / 128,
                    3,
                )
            )
        print(op, *times)


if __name__ == "__main__":
    main()
