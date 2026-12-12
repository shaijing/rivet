"""Measure multi-root graphs with shared subexpressions in a release build."""

import argparse
import gc
import os
import statistics
import time
from pathlib import Path

from rivet import Tensor
from rivet.autograd import gradients, vjp


def memory(label):
    status = Path("/proc/self/status")
    if status.exists():
        fields = {
            k: v.split()[0]
            for line in status.read_text().splitlines()
            if line.startswith(("VmRSS:", "VmHWM:"))
            for k, v in [line.split(":")]
        }
        print(label, "RSS_KiB", fields["VmRSS"], "peak_KiB", fields["VmHWM"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--depth", type=int, default=512)
    parser.add_argument("--side", type=int, default=4)
    parser.add_argument("--cpu", type=int)
    args = parser.parse_args()
    if min(args.runs, args.depth, args.side) < 1:
        parser.error("runs, depth and side must be positive")
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    print(args, "RAYON_NUM_THREADS", os.getenv("RAYON_NUM_THREADS"))
    x = Tensor.ones((args.side, args.side), dtype="float32")
    y = x * 2.0
    seeds = (x, y)

    def model(a, b):
        z = a
        for _ in range(args.depth):
            branch = z + b
            z = (branch + branch) * 0.5
        return z * b, z

    def measure(label, f, n):
        samples = []
        for _ in range(n):
            start = time.perf_counter_ns()
            result = f()
            samples.append((time.perf_counter_ns() - start) / 1000)
            del result
        print(
            label,
            "median_us",
            round(statistics.median(samples), 3),
            "min_us",
            round(min(samples), 3),
            "max_us",
            round(max(samples), 3),
        )

    memory("start")
    measure("untracked", lambda: model(x, y), args.runs)
    measure("construct_release", lambda: vjp(model, x, y), args.runs)
    values, pb = vjp(model, x, y)
    memory("held")
    measure("first_pullback", lambda pb=pb: pb(seeds), 1)
    memory("backward")
    measure("repeated_pullback", lambda pb=pb: pb(seeds), args.runs)
    dx, dy = pb(seeds)
    assert dx.numpy()[0, 0] == 4 and dy.numpy()[0, 0] == 6 * args.depth + 1
    a, b = x.require_grad(), y.require_grad()
    roots = model(a, b)
    measure(
        "direct_query",
        lambda roots=roots, a=a, b=b: gradients(roots, (a, b), seeds),
        args.runs,
    )
    assert a.grad is b.grad is None
    del pb, values, roots, dx, dy, a, b
    gc.collect()
    memory("released")


if __name__ == "__main__":
    main()
