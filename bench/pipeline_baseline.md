# Pipeline Phase-0 baseline

Recorded on 2026-09-21 in the local release environment.

The complete matrix is emitted by:

```bash
cargo run -j 12 -p rivet-vision --release --no-default-features \
  --example pipeline_baseline_bench
```

The benchmark covers decode-only, random crop, crop+flip, crop+normalize,
crop+normalize+CHW, full CIFAR, and ImageNet-style
`RandomResizedCrop + Flip + ColorJitter + Normalize + CHW`. Each workload is
run with workers `0/1/4/physical-core-count` and prefetch `0/1/2`, and prints
`first_ms`, steady-state `steady_ms`, and `img_s` for every combination.

Reference run configuration:

```text
samples=256 batch=32 batches=8 physical_cores=24
```

Representative steady-state results from that run:

| workload | workers | prefetch | first ms | steady ms | img/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| decode | 0 | 0 | 0.330 | 0.265 | 120818 |
| decode | 4 | 2 | 0.114 | 0.091 | 350228 |
| random_crop | 4 | 2 | 0.048 | 0.027 | 293384 |
| random_crop_normalize_chw | 4 | 2 | 0.041 | 0.028 | 283191 |
| full_cifar | 4 | 2 | 0.047 | 0.033 | 242940 |
| imagenet_style | 4 | 2 | 27.387 | 12.952 | 2471 |
| imagenet_style | 24 | 2 | 16.730 | 3.853 | 8304 |

The executable output, rather than these representative rows, is the
authoritative baseline for future Phase comparisons.


## Decoded CIFAR-10 worker sweep

Build the release Python extension with `maturin develop --release -j 12`,
then run:

```bash
.venv/bin/python bench/compare_cifar10_torchvision_rivet_decoded.py \
  --offline --batch 128 --worker-sweep --epochs 3
```

The default sweep runs with 0, 1, 2, 4, 8, and 16 workers. Pass counts after
`--worker-sweep` to override the list. It reuses one decoded CIFAR-10 cache to measure
`Normalize().hwc_to_chw()` and `ToTensor().Normalize()` separately. Steady
throughput excludes the first epoch. Each pipeline's speedup is relative to
the first worker count passed to `--worker-sweep`. Omit `--worker-sweep` for
the usual torchvision comparison at one selected worker count.

### Diagnosing allocator effects on Linux

If the standalone sweep runs much slower than the torchvision comparison
at the same worker count, check minor page faults. With glibc's allocator,
repeat the sweep with a higher heap trim threshold for this process only.

```bash
MALLOC_TRIM_THRESHOLD_=16777216 \
  .venv/bin/python bench/compare_cifar10_torchvision_rivet_decoded.py \
  --offline --batch 128 --worker-sweep --epochs 3
```

This can reduce repeated page faults at the cost of retaining more memory.
Compare both revisions with identical allocator settings and report the
default and tuned runs separately. The single-worker-count comparison runs
torchvision first, so its allocation history differs from the standalone sweep.

## Rust transform pipeline worker sweep

```bash
cargo bench -j 12 -p rivet-vision --bench pipeline_workers
```

This Criterion bench uses in-memory synthetic RGB inputs and compares 0, 1,
2, 4, 8, and 16 workers with batch size 128 and prefetch 2. The workloads
cover these pipeline families:

- Dense normalization, crop and flip with both normalization orders, and
  center crop with one-channel grayscale.
- Resized crop with color jitter, affine with Gaussian blur, perspective
  with Gaussian noise, and both RandomSnow methods.
- RandAugment with random erasing, nested RandomChoice and RandomApply,
  and five-crop normalization.
- PNG decode with resize, JPEG decode with random crop, and sample
  augmentation followed by batch-level MixUp or CutMix.

Each iteration compiles and primes the loader before timing the remaining
batches. Throughput counts source images, including for five-crop.

To run one worker and transform combination:

```bash
cargo bench -j 12 -p rivet-vision --bench pipeline_workers -- \
  'pipeline_workers/crop_flip_to_tensor_normalize/workers=16'
```
