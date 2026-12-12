"""Measure a checkpoint policy in a fresh process with one nontrivial stage per 8."""

import argparse
import gc
import os
import statistics
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from rivet import Tensor
from rivet.autograd import checkpoint_sequential


def expensive(x):
    return x.sin().tanh().sin().tanh()


def memory():
    status = Path("/proc/self/status")
    if not status.exists():
        return None, None
    fields = {
        key: int(value.split()[0])
        for key, value in (
            line.split(":", 1) for line in status.read_text().splitlines()
        )
        if key in {"VmRSS", "VmHWM"}
    }
    return fields["VmRSS"], fields["VmHWM"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("save", "fixed", "cost"), required=True)
    parser.add_argument("--depth", type=int, default=32)
    parser.add_argument("--side", type=int, default=256)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--cpu", type=int)
    args = parser.parse_args()
    if min(args.depth, args.side, args.runs) < 1:
        parser.error("runs, side and depth must be positive")
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    print(args, "RAYON_NUM_THREADS", os.getenv("RAYON_NUM_THREADS"))
    stages = [expensive if i % 8 == 7 else Tensor.sin for i in range(args.depth)]
    costs = [4 if stage is expensive else 1 for stage in stages]
    x = Tensor.full((args.side, args.side), 0.125, dtype="float32").require_grad()
    timings = []
    print("start RSS_KiB peak_KiB", *memory())
    for i in range(args.runs):
        t0 = perf_counter_ns()
        loss = checkpoint_sequential(
            stages, x, policy=args.policy, segment_size=4, costs=costs, budget=3
        ).sum()
        t1 = perf_counter_ns()
        if i == 0:
            print("forward RSS_KiB peak_KiB", *memory())
            print("snapshot_bytes", sum(n.snapshot_bytes for n in loss.graph().nodes))
        t2 = perf_counter_ns()
        dx = loss.gradients().get(x)
        t3 = perf_counter_ns()
        timings.append(((t1 - t0) * 1e-6, (t3 - t2) * 1e-6))
        if i == 0:
            print("backward RSS_KiB peak_KiB", *memory())
            print(
                "loss",
                loss.detach().item(),
                "gradient_sum",
                float(dx.numpy().sum(dtype=np.float64)),
            )
        del loss, dx
        gc.collect()
    assert x.grad is None
    print("released RSS_KiB peak_KiB", *memory())
    print(
        "median forward_ms backward_ms",
        *[
            round(statistics.median(samples), 3)
            for samples in zip(*timings, strict=True)
        ],
    )


if __name__ == "__main__":
    main()
