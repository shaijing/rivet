"""Compare resident float32 Python matmul on Rivet, PyTorch and JAX.

Build Rivet with maturin develop --release -j 12 --features cuda,xla-cuda-13.
Run each backend in a separate process to isolate runtimes and GPU allocators.
Latency synchronizes every operation. Queued mode synchronizes every 16.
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

RIVET_DEVICES = {
    "rivet_native_cpu": "cpu",
    "rivet_cubecl_cuda": "cuda:0",
    "rivet_xla_cpu": "xla:cpu",
    "rivet_xla_cuda": "xla:cuda:0",
}
BACKENDS = (*RIVET_DEVICES, "torch_cpu", "torch_cuda", "jax_cpu", "jax_cuda")
SHAPES = ("64", "256", "1024", "2048", "128x768x3072")
DEPTHS = {"latency": 1, "queued": 16}


def shape(text):
    try:
        dims = tuple(map(int, text.lower().split("x")))
    except ValueError:
        dims = ()
    if len(dims) not in (1, 3) or min(dims) < 1:
        raise argparse.ArgumentTypeError("expected a positive N or MxKxN")
    return dims * 3 if len(dims) == 1 else dims


def backend(name, threads):
    """Return upload, synchronize, download and version for this worker."""
    cuda = name.endswith("_cuda")
    if name in RIVET_DEVICES:
        from importlib.metadata import version

        import rivet as rv

        device = RIVET_DEVICES[name]

        def upload(a):
            x = rv.Tensor.from_numpy(a).to_device(device)
            if x.device != device:
                raise RuntimeError(f"expected {device}, got {x.device}")
            return x

        return (
            upload,
            None if device == "cpu" else lambda outputs: outputs[0].synchronize(),
            lambda x: x.cpu().numpy(),
            version("rivetml"),
        )

    if name.startswith("torch_"):
        import torch

        torch.set_num_threads(threads)
        if cuda:
            torch.backends.cuda.matmul.fp32_precision = "tf32"
        device = "cuda:0" if cuda else "cpu"
        return (
            lambda a: torch.from_numpy(a).to(device),
            (lambda _: torch.cuda.synchronize(0)) if cuda else None,
            lambda x: x.cpu().numpy(),
            torch.__version__,
        )

    # Restrict initialization to the requested platform. Never fall back to CPU.
    os.environ["JAX_PLATFORMS"] = "cuda" if cuda else "cpu"
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    import jax
    import numpy as np

    jax.config.update(
        "jax_default_matmul_precision", "tensorfloat32" if cuda else "highest"
    )
    device = jax.devices()[0]
    return (
        lambda a: jax.device_put(a, device),
        jax.block_until_ready,
        np.asarray,
        jax.__version__,
    )


def measure(a, b, wait, depth, sample_ms, repeats):
    def run(groups):
        start = time.perf_counter_ns()
        for _ in range(groups):
            # Keep every result alive until completion, including independent JAX calls.
            outputs = [a @ b for _ in range(depth)]
            if wait is not None:
                wait(outputs)
            del outputs
        return time.perf_counter_ns() - start

    # Calibrate after compilation, allowing slow cases to use one complete group.
    run(1)
    groups = 1
    while (elapsed := run(groups)) < 10_000_000:
        groups *= 2
    groups = max(1, round(groups * sample_ms * 1_000_000 / elapsed))
    samples = [run(groups) / (groups * depth) for _ in range(repeats)]
    return statistics.median(samples), groups * depth


def worker(name, options):
    import numpy as np

    upload, wait, download, version = backend(name, options.threads)
    rows = []
    for m, k, n in options.shapes:
        # Identical dyadic operands across frameworks, exactly representable in TF32.
        rng = np.random.default_rng(42)

        lhs, rhs = (
            rng.integers(-16, 16, dims, dtype=np.int16).astype(np.float32) / 16
            for dims in ((m, k), (k, n))
        )
        expected = lhs @ rhs
        a, b = upload(lhs), upload(rhs)
        actual = download(a @ b)
        np.testing.assert_array_equal(actual, expected, strict=True, err_msg=name)
        del actual, expected
        for mode in options.modes:
            ns, count = measure(
                a, b, wait, DEPTHS[mode], options.sample_ms, options.repeats
            )
            rows.append(
                {
                    "backend": name,
                    "version": version,
                    "mode": mode,
                    "queue_depth": DEPTHS[mode],
                    "threads": options.threads,
                    "shape": f"{m}x{k}x{n}",
                    "median_us": ns / 1000,
                    "tflops": 2 * m * k * n / ns / 1000,
                    "products_per_sample": count,
                    "repeats": options.repeats,
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backends", nargs="+", choices=BACKENDS, default=BACKENDS)
    parser.add_argument(
        "--shapes", nargs="+", type=shape, default=list(map(shape, SHAPES))
    )
    parser.add_argument("--modes", nargs="+", choices=DEPTHS, default=list(DEPTHS))
    parser.add_argument(
        "--threads",
        type=int,
        default=12,
        help="BLAS, OpenMP, Rayon and PyTorch threads",
    )
    parser.add_argument("--sample-ms", type=int, default=80)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--worker", choices=BACKENDS, help=argparse.SUPPRESS)
    options = parser.parse_args()
    if min(options.threads, options.sample_ms, options.repeats) < 1:
        parser.error("threads, sample-ms and repeats must be positive")
    if options.worker:
        print(json.dumps(worker(options.worker, options)))
        return

    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        env[key] = str(options.threads)
    print(
        f"f32 | threads={options.threads} | median of {options.repeats} | CUDA TF32 allowed",
        flush=True,
    )
    print(
        f"{'backend':19} {'version':16} {'mode':8} {'MxKxN':16} {'us/op':>11} {'TFLOP/s':>10}",
        flush=True,
    )
    rows = []
    for name in options.backends:
        result = subprocess.run(
            [sys.executable, __file__, *sys.argv[1:], "--worker", name],
            env=env,
            stdout=subprocess.PIPE,
            text=True,
            check=True,
        )
        for row in json.loads(result.stdout.strip().splitlines()[-1]):
            rows.append(row)
            print(
                f"{name:19} {row['version']:16} {row['mode']:8} {row['shape']:16} "
                f"{row['median_us']:11.2f} {row['tflops']:10.3f}",
                flush=True,
            )
    if options.csv:
        with options.csv.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
