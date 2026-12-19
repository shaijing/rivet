"""Measure CPU submission and completion latency with periodic PJRT waits.

Build with maturin develop --release -j 12 --features xla.
Run each dispatch mode in a fresh process, e.g.
taskset -c 0-3 .venv/bin/python bench/profile_pjrt_fences.py --dispatch async

By default drop every output and wait on the device. Use --wait batch or
--wait loop to retain the same outputs and compare a scoped group wait
against Python per-output waits. Depth counts expressions per wait.
Compare x*x+x in eager, separately
compiled and whole-expression JIT modes. Executes counts PJRT submissions
per expression, measured outside the timing loop.
Columns are independent medians in microseconds per expression, including
Python overhead. Submit can include execution, especially in sync mode.
"""

import argparse
import time

import numpy as np

import rivet as rv


def sample(fn, client, depth, iterations, mode):
    groups = max(1, iterations // depth)
    submit = wait = 0
    for _ in range(groups):
        start = time.perf_counter_ns()
        if mode == "device":
            for _ in range(depth):
                fn()
        else:
            outputs = [fn() for _ in range(depth)]
        submitted = time.perf_counter_ns()
        if mode == "device":
            client.synchronize()
        elif mode == "batch":
            rv.block_until_ready(outputs)
        else:
            for output in outputs:
                output.block_until_ready()
            del output
        end = time.perf_counter_ns()
        if mode != "device":
            del outputs
        submit += submitted - start
        wait += end - submitted
    return np.array([submit, wait, submit + wait]) / (groups * depth * 1000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispatch", choices=("sync", "async"), required=True)
    parser.add_argument("--wait", choices=("device", "batch", "loop"), default="device")
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--depths", type=int, nargs="+", default=[1, 16, 128, 1024])
    parser.add_argument("--iterations", type=int, default=8192)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if min(args.size, args.iterations, args.repeats, *args.depths) < 1:
        parser.error("all sizes, depths and counts must be positive")

    rv.XlaClient.set_cpu_async_dispatch(args.dispatch == "async")
    client = rv.XlaClient.cpu()
    data = np.ones((args.size, args.size), dtype=np.float32)
    x = rv.Tensor.from_numpy(data).to_device("xla:cpu")
    mul = client.compile(rv.make_ir(lambda a, b: a * b, [x, x]))
    add = client.compile(rv.make_ir(lambda a, b: a + b, [x, x]))

    def staged(t):
        return add(mul(t, t), t)

    fused = client.jit(staged)
    direct = client.jit(lambda t: t * t + t)
    print("dispatch wait expression executes depth submit_us wait_us total_us")
    for name, fn, expected in (
        ("square", x.square, data),
        ("add", lambda: x + x, data + data),
        ("muladd", lambda: x * x + x, data * data + data),
        ("staged", lambda: staged(x), data * data + data),
        ("fused", lambda: fused(x), data * data + data),
        ("jit", lambda: direct(x), data * data + data),
    ):
        before = client.thread_execute_count()
        actual = fn()
        executes = client.thread_execute_count() - before
        np.testing.assert_array_equal(actual.cpu().numpy(), expected, strict=True)
        del actual
        for depth in args.depths:
            sample(fn, client, depth, args.iterations, args.wait)
            runs = [
                sample(fn, client, depth, args.iterations, args.wait)
                for _ in range(args.repeats)
            ]
            print(
                args.dispatch,
                args.wait,
                name,
                executes,
                depth,
                *np.median(runs, axis=0).round(3),
                flush=True,
            )


if __name__ == "__main__":
    main()
