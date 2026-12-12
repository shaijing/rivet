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

### Decoded CIFAR-10 results on 2026-12-12

Commit `970fc81` ran on an Intel Core Ultra 7 270K Plus with Rust 1.100.1,
Python 3.13.15, PyTorch 2.14.0+cu130, TorchVision 0.29.0+cu130, OpenBLAS
0.3.29 and mimalloc. Both modes used the full offline training split
(`torch:CIFAR10`, PNG, disk), batch size 128, crop size 32 and padding 4.
Each command ran five times in separate processes. Each cell reports
steady images per second across epochs 2 and 3. All samples are included.

For the four-worker comparison, run

```bash
.venv/bin/python bench/compare_cifar10_torchvision_rivet_decoded.py \
  --offline --batch 128 --workers 4 --epochs 3
```

Rivet used `Normalize().hwc_to_chw()` and achieved **27.34×** TorchVision's
mean steady throughput. Median dataset load times were 0.455 s for
TorchVision and 0.006 s for Rivet. Rivet spent a further 0.612 s (median)
building its decoded cache. Median first-epoch times were 1.011 s and
0.069 s respectively. These costs are excluded from steady throughput.

| Pipeline | Workers | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Mean | Median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TorchVision | 4 | 50,814 | 50,933 | 52,511 | 48,489 | 49,720 | 50,493 | 50,814 |
| Rivet decoded | 4 | 1,409,951 | 1,431,137 | 1,333,287 | 1,377,959 | 1,350,809 | 1,380,629 | 1,377,959 |

The independent worker sweeps below reused one decoded cache per run.
The fourth sweep measured 402,464 img/s for Normalize → CHW at zero
workers, pulling the mean below the median of 674,297 img/s.

| Rivet pipeline | Workers | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Mean | Median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Normalize → CHW | 0 | 674,297 | 676,655 | 675,280 | 402,464 | 670,542 | 619,848 | 674,297 |
| Normalize → CHW | 1 | 667,479 | 668,548 | 668,473 | 651,303 | 661,024 | 663,365 | 667,479 |
| Normalize → CHW | 2 | 1,048,631 | 1,079,829 | 1,057,444 | 1,034,308 | 1,037,930 | 1,051,628 | 1,048,631 |
| Normalize → CHW | 4 | 1,433,252 | 1,394,598 | 1,273,409 | 1,446,047 | 1,428,939 | 1,395,249 | 1,428,939 |
| Normalize → CHW | 8 | 1,430,851 | 1,428,030 | 1,429,831 | 1,345,038 | 1,408,551 | 1,408,460 | 1,428,030 |
| Normalize → CHW | 16 | 1,339,661 | 1,371,214 | 1,424,263 | 1,422,095 | 1,414,477 | 1,394,342 | 1,414,477 |
| ToTensor → Normalize | 0 | 237,586 | 239,354 | 238,138 | 235,330 | 237,251 | 237,532 | 237,586 |
| ToTensor → Normalize | 1 | 267,508 | 269,120 | 267,139 | 268,015 | 266,861 | 267,729 | 267,508 |
| ToTensor → Normalize | 2 | 940,499 | 921,579 | 915,996 | 923,988 | 925,571 | 925,527 | 923,988 |
| ToTensor → Normalize | 4 | 1,387,816 | 1,393,865 | 1,389,284 | 1,400,894 | 1,414,757 | 1,397,323 | 1,393,865 |
| ToTensor → Normalize | 8 | 1,361,286 | 1,425,982 | 1,194,588 | 1,280,848 | 1,429,651 | 1,338,471 | 1,361,286 |
| ToTensor → Normalize | 16 | 1,404,269 | 1,419,121 | 1,413,715 | 1,409,596 | 1,399,326 | 1,409,205 | 1,409,596 |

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
