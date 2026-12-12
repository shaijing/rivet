"""Compare a batch of two-output VJPs with repeated pullbacks in fresh processes.

Build the release extension first. Linux VmHWM and VmRSS are in KiB. Timing
includes producing both dense gradient batches, excludes the single forward,
and excludes per-lane equality checks against the reusable pullback.
"""

import argparse
import gc
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from rivet import Tensor
from rivet.autograd import vjp


def memory():
    status = Path("/proc/self/status").read_text()
    fields = {
        line.split(":")[0]: int(line.split()[1])
        for line in status.splitlines()
        if line.startswith(("VmRSS:", "VmHWM:"))
    }
    return fields["VmRSS"], fields["VmHWM"]


def measure(args):
    x = Tensor.full((args.width,), 1.25, dtype=args.dtype)
    y = Tensor.full((args.width,), 0.75, dtype=args.dtype)
    _, pb = vjp(lambda a, b: (a * b, a + b), x, y)
    shape = (args.batch, args.width)
    a = Tensor.arange(0, args.width * args.batch, dtype=args.dtype).reshape(shape)
    b = Tensor.full(shape, -0.5, dtype=args.dtype)
    pb((a[0], b[0]))

    def repeat():
        rows = [pb((a[i], b[i])) for i in range(args.batch)]
        return tuple(Tensor.stack(column) for column in zip(*rows, strict=True))

    def batched():
        return pb.batched((a, b), chunk_size=args.tile)

    target = batched if args.tile else repeat
    before, old_peak = memory()
    samples = []
    for _ in range(args.runs):
        start = time.perf_counter_ns()
        result = target()
        samples.append((time.perf_counter_ns() - start) / 1e3)
        del result
    gc.collect()
    released, peak = memory()
    # Do this after recording the peak so verification allocations are excluded.
    actual = target()
    for i in range(args.batch):
        for full, expected in zip(actual, pb((a[i], b[i])), strict=True):
            np.testing.assert_array_equal(full[i].numpy(), expected.numpy())
    median = statistics.median(samples)
    print(
        args.tile or "repeat",
        f"{median:.3f}",
        round(1e6 * args.batch / median),
        before,
        peak,
        peak - old_peak,
        released,
        " ".join(f"{t:.3f}" for t in samples),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--chunks", type=int, nargs="+", default=[1, 4, 16, 64])
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--tile", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.width, args.batch, args.runs, *args.chunks) < 1:
        parser.error("width, batch, runs and chunk sizes must be positive")
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    if args.tile is not None:
        measure(args)
        return
    print(args, "RAYON_NUM_THREADS", os.getenv("RAYON_NUM_THREADS"), flush=True)
    print(
        "chunk median_us lanes/s rss_before_kib peak_kib peak_growth_kib rss_after_kib samples_us",
        flush=True,
    )
    for tile in (0, *args.chunks):
        subprocess.run(
            [sys.executable, __file__, *sys.argv[1:], "--tile", str(tile)], check=True
        )


if __name__ == "__main__":
    main()
