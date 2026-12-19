"""Compare MLP forward and parameter gradients on resident float32 tensors.

Shape is batch x input x hidden x output. No optimizer or host transfers
are included in the timed step. See compare_matmul.py for build requirements.
"""

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

from compare_matmul import BACKENDS, backend

CASES = {
    **{name: name for name in BACKENDS},
    **{f"rivet_jit_{d}": f"rivet_xla_{d}" for d in ("cpu", "cuda")},
    **{f"torch_compile_{d}": f"torch_{d}" for d in ("cpu", "cuda")},
}


def shape(text):
    try:
        dims = tuple(map(int, text.lower().split("x")))
    except ValueError:
        dims = ()
    if len(dims) != 4 or min(dims) < 1:
        raise argparse.ArgumentTypeError("expected positive BxIxHxO")
    return dims


def data(dims):
    import numpy as np

    batch, inputs, hidden, outputs = dims
    rng = np.random.default_rng(42)

    def rand(*sizes, scale=1.0):
        return (rng.standard_normal(sizes) * scale).astype(np.float32)

    return (
        rand(batch, inputs),
        rand(batch, outputs),
        rand(inputs, hidden, scale=inputs**-0.5),
        rand(hidden, scale=0.1),
        rand(hidden, outputs, scale=hidden**-0.5),
        rand(outputs, scale=0.1),
    )


def reference(values):
    """Independent analytical backward pass in double precision."""
    import numpy as np

    x, target, w, b, v, c = (a.astype(np.float64) for a in values)
    h = np.tanh(x @ w + b)
    error = h @ v + c - target
    dy = error * (2 / error.size)
    dh = (dy @ v.T) * (1 - h * h)
    return (np.mean(error**2), x.T @ dh, dh.sum(0), h.T @ dy, dy.sum(0))


def make_step(name):
    def loss(x, target, w, b, v, c):
        h = (x @ w + b).tanh()
        return (h @ v + c - target).square().mean()

    if name.startswith("rivet"):
        import rivet as rv

        def step(x, target, *params):
            value, grads = rv.value_and_grad(lambda *p: loss(x, target, *p), params)
            return (value, *grads)

        return rv.jit(step) if "jit" in name else step

    if name.startswith("torch"):
        import torch

        # Use the same functional AD transform in eager and compiled runs.
        differentiate = torch.func.grad_and_value(loss, argnums=(2, 3, 4, 5))

        def step(*args):
            grads, value = differentiate(*args)
            return (value, *grads)

        return torch.compile(step, fullgraph=True) if "compile" in name else step

    import jax
    import jax.numpy as jnp

    def jax_loss(x, target, w, b, v, c):
        h = jnp.tanh(x @ w + b)
        return jnp.square(h @ v + c - target).mean()

    differentiate = jax.value_and_grad(jax_loss, argnums=(2, 3, 4, 5))

    @jax.jit
    def step(*args):
        value, grads = differentiate(*args)
        return (value, *grads)

    return step


def worker(opt):
    import numpy as np

    upload, wait, download, version = backend(CASES[opt.worker], opt.threads)
    step = make_step(opt.worker)
    values = data(opt.shape)
    expected = reference(values)
    args = tuple(map(upload, values))
    if wait:
        wait(args)

    def run():
        result = step(*args)
        if wait:
            wait(result)
        return result

    start = time.perf_counter_ns()
    result = run()
    first_ms = (time.perf_counter_ns() - start) / 1e6
    errors = []
    for label, tensor, ref in zip(
        ("loss", "dw1", "db1", "dw2", "db2"), result, expected, strict=True
    ):
        actual = download(tensor)
        if actual.shape != ref.shape or actual.dtype != np.float32:
            raise ValueError(f"{label}: unexpected {actual.shape} {actual.dtype}")
        relative = np.linalg.norm(actual - ref) / max(np.linalg.norm(ref), 1e-12)
        if not relative <= 0.005:
            raise ValueError(f"{opt.worker} {label}: relative L2 error {relative}")
        errors.append(float(relative))
    del result
    for _ in range(opt.warmup):
        run()
    times = []
    for _ in range(opt.repeats):
        start = time.perf_counter_ns()
        for _ in range(opt.iters):
            run()
        times.append((time.perf_counter_ns() - start) / opt.iters / 1e6)
    ms = statistics.median(times)
    return {
        "backend": opt.worker,
        "version": version,
        "shape": "x".join(map(str, opt.shape)),
        "first_ms": first_ms,
        "median_ms": ms,
        "examples_s": opt.shape[0] * 1000 / ms,
        "max_relative_l2": max(errors),
        "threads": opt.threads,
        "iters": opt.iters,
        "repeats": opt.repeats,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=shape, default="256x512x1024x128")
    parser.add_argument("--backends", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--worker", choices=CASES, help=argparse.SUPPRESS)
    opt = parser.parse_args()
    if min(opt.threads, opt.iters, opt.repeats, opt.warmup) < 1:
        parser.error("counts must be positive")
    if opt.worker:
        print(json.dumps(worker(opt)))
        return
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        env[key] = str(opt.threads)
    print(f"f32 MLP forward + backward | {opt.shape} | synchronized | JAX uses jit")
    print(
        f"{'backend':19} {'first ms':>10} {'median ms':>11} {'examples/s':>12} {'max rel L2':>12}",
        flush=True,
    )
    rows = []
    for name in opt.backends:
        proc = subprocess.run(
            [sys.executable, __file__, *sys.argv[1:], "--worker", name],
            env=env,
            stdout=subprocess.PIPE,
            text=True,
            check=True,
        )
        row = json.loads(proc.stdout.strip().splitlines()[-1])
        rows.append(row)
        print(
            f"{name:19} {row['first_ms']:10.2f} {row['median_ms']:11.4f} {row['examples_s']:12.0f} {row['max_relative_l2']:12.2e}",
            flush=True,
        )
    if opt.csv:
        with opt.csv.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
