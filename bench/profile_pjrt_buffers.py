"""Profile the lifetime of independent Rivet XLA CPU square outputs on Linux.

Build with maturin develop --release -j 12 --features xla.
Run with taskset -c 0-3 .venv/bin/python bench/profile_pjrt_buffers.py
Use --pool-bytes 0 to disable retention. To test glibc heap retention, prefix with
MALLOC_MMAP_THRESHOLD_=1048576 MALLOC_TRIM_THRESHOLD_=16777216

Each case starts in a fresh process. Eager and JIT hold a full group of
outputs until a device barrier, then drop them. Donation transfers each JIT
input allocation to the next iteration. Timings include Python overhead.
Minor faults count process-wide page faults without disk I/O. RSS measures
resident pages after warmup and after the timed groups, including allocator
caches. Neither metric directly counts PJRT allocations.
"""

import argparse
import os
import resource
import statistics
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

CASES = ("eager", "jit", "donate")


def rss_mib():
    pages = int(Path("/proc/self/statm").read_text().split()[1])
    return pages * os.sysconf("SC_PAGE_SIZE") / 2**20


def profile(opt):
    import numpy as np

    import rivet as rv

    rv.XlaClient.set_cpu_async_dispatch(opt.dispatch == "async")
    if opt.pool_bytes is not None:
        rv.XlaClient.set_cpu_pool_capacity(opt.pool_bytes)
    client = rv.XlaClient.cpu()
    data = np.ones((opt.size, opt.size), dtype=np.float32)
    data[::2] = -1
    expected = np.square(data)
    host = rv.Tensor.from_numpy(data)
    step = client.jit(lambda x: x.square())
    inputs = [client.put(host) for _ in range(opt.depth)]
    if opt.worker == "eager":
        inputs = [x.to_device_tensor() for x in inputs]
        run = rv.Tensor.square
    elif opt.worker == "jit":
        run = step.run_buffers
    else:

        def run(x):
            return step.run_buffers(x, donate_argnums=(0,))

    client.synchronize()
    outputs = [run(x) for x in inputs]
    client.synchronize()
    if opt.worker == "donate":
        assert all(x.is_donated() for x in inputs)
        inputs = outputs
    for output in outputs:
        actual = output.cpu() if opt.worker == "eager" else output.to_tensor()
        np.testing.assert_array_equal(actual.numpy(), expected, strict=True)
    del output, outputs, actual

    def sample(groups):
        nonlocal inputs
        submit = wait = release = 0
        before = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
        for _ in range(groups):
            start = perf_counter_ns()
            results = [run(x) for x in inputs]
            launched = perf_counter_ns()
            client.synchronize()
            ready = perf_counter_ns()
            if opt.worker == "donate":
                inputs = results
            del results
            end = perf_counter_ns()
            submit += launched - start
            wait += ready - launched
            release += end - ready
        faults = resource.getrusage(resource.RUSAGE_SELF).ru_minflt - before
        count = groups * opt.depth
        return [
            ns / (1000 * count)
            for ns in (submit, wait, release, submit + wait + release)
        ] + [faults / count]

    sample(50)
    initial = rss_mib()
    start_info = client.cpu_pool_info()
    samples = []
    rss = []
    for _ in range(opt.repeats):
        samples.append(sample(opt.groups))
        rss.append(rss_mib())
    end_info = client.cpu_pool_info()
    for x in inputs:
        actual = x.cpu() if opt.worker == "eager" else x.to_tensor()
        np.testing.assert_array_equal(
            actual.numpy(), expected if opt.worker == "donate" else data, strict=True
        )
    medians = [statistics.median(values) for values in zip(*samples, strict=True)]
    print(
        f"{opt.dispatch:6} {opt.worker:7}"
        + "".join(f"{v:10.2f}" for v in (*medians, initial, max(rss), rss[-1]))
        + "".join(
            f"{end_info[k] - start_info[k]:10d}"
            for k in ("hits", "misses", "donations")
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--pool-bytes", type=int, help="override CPU pool capacity")
    parser.add_argument("--depth", type=int, default=16)
    parser.add_argument("--groups", type=int, default=150)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--dispatch", choices=("async", "sync"))
    parser.add_argument("--worker", choices=CASES, help=argparse.SUPPRESS)
    opt = parser.parse_args()
    if min(opt.size, opt.depth, opt.groups, opt.repeats) < 1:
        parser.error("size, depth, groups and repeats must be positive")
    if opt.pool_bytes is not None and opt.pool_bytes < 0:
        parser.error("pool size must be nonnegative")
    if opt.worker:
        profile(opt)
        return
    print(
        f"f32 {opt.size}x{opt.size} | depth={opt.depth} | median us/op | faults/op | RSS MiB",
        flush=True,
    )
    print(
        "mode   case       submit      wait   release     total    faults  RSS warm   RSS max   RSS end      hits    misses donations",
        flush=True,
    )
    for mode in [opt.dispatch] if opt.dispatch else ["async", "sync"]:
        for case in CASES:
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    *sys.argv[1:],
                    "--dispatch",
                    mode,
                    "--worker",
                    case,
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
