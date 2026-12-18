# CUDA square matrix multiplication

On 2026-12-18, JAX had the highest FP16 throughput and PyTorch had the
highest full FP32 throughput at all three sizes on one NVIDIA GeForce RTX 4070 Ti.
At N = 4096, CubeCL reached 79.3% of PyTorch throughput in FP16 and 62.1% in
FP32. These measurements cover the selected framework implementations only.
The benchmark does not run Rivet kernels.

## Results

Each cell gives **TFLOP/s (ms per multiplication)** for two N × N matrices.
Throughput uses 2N³ operations divided by the median time per multiplication.

| Precision | N | JAX | PyTorch | CubeCL via CubeK |
| --- | ---: | ---: | ---: | ---: |
| FP16 | 1024 | 57.93 (0.0371) | 51.36 (0.0418) | 30.12 (0.0713) |
| FP16 | 2048 | 73.01 (0.2353) | 71.08 (0.2417) | 53.02 (0.3240) |
| FP16 | 4096 | 81.52 (1.6860) | 79.83 (1.7217) | 63.30 (2.1712) |
| FP32 | 1024 | 21.49 (0.0999) | 22.81 (0.0941) | 9.76 (0.2199) |
| FP32 | 2048 | 26.23 (0.6549) | 26.61 (0.6456) | 13.59 (1.2645) |
| FP32 | 4096 | 26.32 (5.2215) | 28.05 (4.8999) | 17.42 (7.8903) |

## Method

The [Python harness](../../bench/compare_cuda_matmul.py) generates identical
inputs for each backend from a uniform distribution on [-1, 1) with seed 42.
Each backend runs in a separate process on the first visible GPU. After 10
warmup calls, the harness times five groups of 50 calls, synchronizing at
the end of each group. It divides each group time by 50 and reports the median
of those five values. Times include host dispatch and output management.
Compilation, input transfers, output readback and validation are excluded.

- JAX 0.12.1 uses JIT-compiled `jnp.matmul` and manages output buffers.
- PyTorch 2.14.0+cu130 uses `torch.mm` with a reusable output buffer and
  disables reduced-precision FP16 reductions.
- The [Rust runner](../../bench/cubecl_matmul/src/main.rs) uses CubeCL 0.10.0
  and CubeK 0.2.0 in release mode with a reusable output buffer. FP16 uses
  `Strategy::Auto`. FP32 uses `Strategy::SimpleUnit` because automatic
  selection can lower FP32 operands to TF32. JAX and PyTorch both use
  `highest` precision for FP32.

All runs passed checks on a 16 × 16 grid of output elements. The original
FP16 run used a CPU FP32 reference. The FP32 run and the current harness
use a CPU FP64 reference.

## Reproduction

Run from the repository root with CUDA-enabled PyTorch, NumPy, Cargo and
the CUDA toolkit installed. The recorded machine used driver 620.85.02
and CUDA toolkit 13.5. The commands select CUDA 13.4 bindings, the latest
supported by cudarc 0.19.10, and install JAX in a temporary directory.

```bash
jax_dir=$(mktemp -d)
uv pip install --python .venv/bin/python --target "$jax_dir"   jax==0.12.1 jax-cuda13-plugin==0.12.1 jax-cuda13-pjrt==0.12.1
export PYTHONPATH="$jax_dir${PYTHONPATH:+:$PYTHONPATH}"
export PATH="/usr/local/cuda/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDARC_CUDA_VERSION=13040
for dtype in fp16 fp32; do
  .venv/bin/python bench/compare_cuda_matmul.py --dtype "$dtype"     --sizes 1024 2048 4096 --warmup 10 --iters 50 --repeats 5
done
```
