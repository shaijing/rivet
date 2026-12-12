"""Measure optional diagnostics against explicit base and retained backward calls."""

import argparse
import os
from contextlib import nullcontext
from statistics import median
from timeit import repeat

from rivet import Tensor, autograd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--runs", type=int, default=7)
    args = parser.parse_args()
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    for size in [16, 4096]:
        x = Tensor.ones((size,), dtype="float32").require_grad()
        modes = ["off"]
        if hasattr(autograd, "detect_anomaly"):
            modes.extend(["retain", "observe", "detect"])
        for mode in modes:

            def work(mode=mode, x=x):
                with autograd.detect_anomaly() if mode == "detect" else nullcontext():
                    z = x.square()
                    if mode == "retain":
                        z.retain_grad()
                    if mode == "observe":
                        z.register_hook(lambda g: None)
                    z.sin().sum().backward()
                    x.zero_grad()

            work()
            times = repeat(work, number=500, repeat=args.runs)
            print(size, mode, round(median(times) * 2000, 3), "us")


if __name__ == "__main__":
    main()
