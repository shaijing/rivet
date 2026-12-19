# Tensor and vision performance checks

- Preserve the specialized HWC/NHWC three-channel normalize path and the
  dedicated NHWC-to-NCHW nested loop. Use the typed/static writer to write
  into the final aligned allocation. Avoid intermediate `Vec` buffers,
  per-element dynamic dispatch, callback writes, and avoidable division or
  modulo in hot image kernels.
- The worker-local `ToTensor().Normalize()` fusion uses a lookup table with
  the same F32 rounding as the separate operations. Preserve contiguous CHW
  output and the fallback for unsupported channels or strides. The direct
  U8 normalize path uses different arithmetic.
- Before merging changes to tensor construction or vision transforms, run
  the relevant targeted tests and the decoded CIFAR benchmark in release
  mode. Compare steady throughput on the same machine against the previous
  implementation, using the same pipeline and worker count. Investigate
  meaningful regressions before changing a specialized kernel.

## CIFAR-10 decoded benchmark reference

Run the benchmark from the repository root after a Release build.

```bash
maturin develop --release -j 12
.venv/bin/python bench/compare_cifar10_torchvision_rivet_decoded.py \
  --offline --batch 128 --workers 4 --epochs 3
```

The benchmark submits one Vision pipeline for all output types. NumPy
output uses the CPU path and includes array export. Use `--device cpu` or
`--device cuda:0` to measure tensor output including the final device wait.
Both tensor modes keep four batches in flight. The loader defaults to two
prefetched batches on CPU and submits this fused CUDA pipeline directly.
Use `--device-prefetch 2` to measure CUDA with a background producer.
The benchmark sets seed 42 and advances the epoch for every pass. The
timer includes loader setup and augmentation for the final short batch.

On 2026-12-07, five offline Release runs of the implementation committed as
`4145456` with Rust `1.99.1` produced steady throughput of `1,238,853`,
`1,254,074`, `1,248,034`, `1,247,516`, and `1,245,610` img/s. The
arithmetic mean was **1,246,817 img/s**, the median was **1,247,516 img/s**,
and the range was **1,238,853–1,254,074 img/s**. The historical mean was
1,124,138 img/s at `b323e8f` on 2026-11-26.

The reference measures `Normalize().hwc_to_chw()`. Steady throughput uses
epochs 2 and 3. Rerun several times on the same machine to establish a
comparison baseline when the environment changes.

## Multi-worker regression check

Run the worker sweep after changing worker scheduling, batching, or image conversion placement.

```bash
.venv/bin/python bench/compare_cifar10_torchvision_rivet_decoded.py \
  --offline --batch 128 --worker-sweep --epochs 3
```

The sweep reuses one decoded cache across 0, 1, 2, 4, 8, and 16 workers.
It reports `Normalize().hwc_to_chw()` and `ToTensor().Normalize()`
separately. Compare each pipeline with its own previous results. A single
local Release sweep produced the following values as a reference for the
scaling trend, using the same hot kernels as the five-run benchmark.

| Workers | Normalize then CHW (img/s) | ToTensor then Normalize (img/s) |
| ---: | ---: | ---: |
| 4 | 1,264,793 | 947,080 |
| 8 | 1,296,449 | 1,289,439 |
| 16 | 1,245,695 | 1,235,336 |
