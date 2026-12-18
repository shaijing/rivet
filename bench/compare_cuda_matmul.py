"""Compare FP16 or full FP32 (no TF32) square CUDA matmul on the first visible GPU.

Requires NumPy, CUDA PyTorch, JAX with CUDA, Cargo and the CUDA toolkit.
Example for CUDA 13.5 with cudarc 0.19.10 (bindings through CUDA 13.4):

    CUDARC_CUDA_VERSION=13040 python bench/compare_cuda_matmul.py --dtype fp32 --sizes 1024 4096

Each backend runs in a fresh process. Times include host dispatch and framework
output management (CubeK and torch reuse output, JAX manages its own buffers).
Only the end of each group is synchronized. Compilation, I/O and checks are untimed.
"""

import argparse
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np


def worker(name, dtype, n, warmup, iters, repeats):
    a, b = (np.fromfile(f"{key}.bin", dtype).reshape(n, n) for key in "ab")
    if name == "torch":
        import torch

        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        x, y = (torch.from_numpy(v).cuda() for v in (a, b))
        out = torch.empty_like(x)

        def run(count):
            for _ in range(count):
                torch.mm(x, y, out=out)
            torch.cuda.synchronize()
            return out

    else:
        import jax
        import jax.numpy as jnp

        jax.config.update("jax_default_matmul_precision", "highest")
        gpu = jax.devices("cuda")[0]
        x, y = (jax.device_put(v, gpu) for v in (a, b))
        mm = jax.jit(jnp.matmul)

        def run(count):
            for _ in range(count):
                result = mm(x, y)
            return result.block_until_ready()

    run(warmup)
    for _ in range(repeats):
        start = time.perf_counter()
        result = run(iters)
        print((time.perf_counter() - start) / iters)
    if name == "torch":
        result = result.cpu().numpy()
    np.asarray(result).tofile("c.bin")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[1024, 2048, 4096])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16")
    opt = parser.parse_args()
    dtype = np.float32 if opt.dtype == "fp32" else np.float16
    print(f"CUDA matmul {opt.dtype}", flush=True)
    counts = [opt.warmup, opt.iters, opt.repeats]
    if min(*opt.sizes, *counts) < 1:
        parser.error("sizes and counts must be positive")

    script = Path(__file__).resolve()
    crate = script.parent / "cubecl_matmul"
    target = crate / "target"
    subprocess.run(
        ["cargo", "build", "--release", "--locked", "-j", "12", "--target-dir", target],
        cwd=crate,
        check=True,
    )
    commands = {
        "jax": [sys.executable, script, "_worker", "jax"],
        "torch": [sys.executable, script, "_worker", "torch"],
        "cubecl": [target / "release/cubecl-matmul-bench"],
    }
    rng = np.random.default_rng(42)
    print("     N  backend   median ms   TFLOP/s", flush=True)
    for n in opt.sizes:
        with tempfile.TemporaryDirectory() as tmp:
            a, b = (rng.uniform(-1, 1, (n, n)).astype(dtype) for _ in range(2))
            a.tofile(Path(tmp, "a.bin"))
            b.tofile(Path(tmp, "b.bin"))
            # Check a grid spanning the output against CPU FP64 dot products.
            idx = np.linspace(0, n - 1, min(16, n), dtype=int)
            ref = a[idx].astype(np.float64) @ b[:, idx].astype(np.float64)
            for name, cmd in commands.items():
                proc = subprocess.run(
                    [*cmd, opt.dtype, *map(str, [n, *counts])],
                    cwd=tmp,
                    check=True,
                    stdout=subprocess.PIPE,
                    text=True,
                )
                samples = list(map(float, proc.stdout.splitlines()))
                if len(samples) != opt.repeats:
                    raise RuntimeError(f"Unexpected timings from {name}")
                path = Path(tmp, "c.bin")
                c = np.fromfile(path, dtype).reshape(n, n)
                path.unlink()
                np.testing.assert_allclose(
                    c[np.ix_(idx, idx)],
                    ref,
                    rtol=1e-5 if dtype == np.float32 else 1e-3,
                    atol=2e-4 if dtype == np.float32 else 0.01,
                    err_msg=f"{name} N={n}",
                )
                sec = statistics.median(samples)
                print(
                    f"{n:6}  {name:7}  {sec * 1000:10.4f}  {2 * n**3 / sec / 1e12:8.2f}",
                    flush=True,
                )


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        worker(
            sys.argv[2],
            np.float32 if sys.argv[3] == "fp32" else np.float16,
            *map(int, sys.argv[4:]),
        )
    else:
        main()
