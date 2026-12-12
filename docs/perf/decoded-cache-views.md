# Decoded image cache views

## Diagnosis

A three-run comparison during the tensor view changes showed a 1.03% drop
in decoded CIFAR-10 throughput. Each run timed only two steady epochs of
roughly 40 ms each. With the same machine, batch size 128 and four workers,
12 interleaved runs per version gave these results in images per second.

| Release build | Mean | Median | Sample standard deviation |
| --- | ---: | ---: | ---: |
| `6e9b4be` | 1,263,553 | 1,266,376 | 9,144 |
| P1 views | 1,266,624 | 1,268,174 | 8,215 |
| P1 views with Clippy fixes | 1,272,215 | 1,275,627 | 12,095 |

The ordering changed across runs. The measurements do not establish a
consistent slowdown from P1. The original difference is small enough for
run-to-run variation to matter.

## Avoiding an intermediate view

Random crop and horizontal flip are sample operations, so the loader calls
`get_many` on the packed decoded cache. A flat byte slab previously required
`narrow` followed by `reshape` for each image. Both share pixel storage, but
each creates a tensor handle and layout. This cost was present before P1.

The cache now builds each uniform slab directly as NHWC. Selecting a row with
`get` yields an HWC tensor with the original strides and storage offset.
This saves one temporary tensor per image, or 50,000 per full training epoch.
A consecutive batch inside a single slab needs only one `narrow`. Mixed shapes
within a slab retain the flat representation. A batch crossing slab boundaries
still gathers the requested rows in order. The transform kernels, worker
count, prefetch depth and pixel allocation size are unchanged.

## Paired validation

Each process loaded its own decoded cache once. The driver called
`_bench_cached_rivet` from the repository benchmark with batch size 128,
four workers, crop size 32, padding 4 and all batches. It alternated the
order of the two processes on each repetition and excluded the first epoch
of every call. These runs compare the same P1 and Clippy changes with
only the cache implementation varied.

| Epochs per run | Runs per build | Flat slab mean (img/s) | NHWC slab mean (img/s) | Change |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 12 | 1,257,195 | 1,312,776 | +4.42% |
| 11 | 6 | 1,259,583 | 1,321,662 | +4.93% |

The NHWC version was faster in 11 of 12 short pairs and all six long
pairs. Results depend on machine load and worker count.

## Full benchmark

```bash
maturin develop --release -j 12
.venv/bin/python bench/compare_cifar10_torchvision_rivet_decoded.py --offline --batch 128 --workers 4 --epochs 3
.venv/bin/python bench/compare_cifar10_torchvision_rivet_decoded.py --offline --batch 128 --worker-sweep --epochs 3
```

Three runs of the full command per build, including torchvision, gave
1,258,940 img/s before and 1,326,912 img/s after the cache change
(+5.40%). The following worker sweep used one run
per build. Each column reports steady images per second.

| Workers | Normalize → CHW before | After | ToTensor → Normalize before | After |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 275,076 | 277,920 | 79,283 | 79,650 |
| 1 | 494,186 | 493,981 | 77,380 | 77,605 |
| 2 | 726,712 | 783,471 | 610,084 | 610,443 |
| 4 | 1,273,767 | 1,348,416 | 971,222 | 1,005,434 |
| 8 | 1,310,569 | 1,371,162 | 1,309,123 | 1,334,960 |
| 16 | 1,266,804 | 1,324,943 | 1,244,623 | 1,305,070 |
