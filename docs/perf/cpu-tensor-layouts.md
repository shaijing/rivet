# CPU tensor layout benchmarks

The baseline is `86a766c` with the same benchmark harness as the optimized tree.
Both builds used the default allocator and GEMM backend on the same machine.
The numbers below are Criterion medians from ten samples per case. Inputs are
prepared before timing. To reproduce the comparison, use the updated bench
targets and manifest on both revisions.

```bash
export RAYON_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
cargo bench -j 12 -p rivet-core-bench --bench tensor_layouts -- --noplot
cargo bench -j 12 -p rivet-core-bench --bench batch_matmul -- 'batch_matmul/matmul/' --noplot
```

The harness reports each input dtype, shape and element strides. Allocation
counts cover Rust allocations and reallocations during a separate warmed call,
including Rayon and Rust GEMM workspaces. They can vary with thread scheduling.
Copied bytes are calculated from the logical payload for materializing copy
operations. Shared views copy zero bytes. Output writes include calculated
results. Neither byte count measures cache traffic, GEMM packing, temporary
dtype conversions or metadata.

## Tensor views and CPU kernels

The base F32 input has shape `[128,128,3]`. Element strides are
`[384,3,1]` for dense data, `[432,3,1]` for a crop starting at column 8,
and `[0,3,1]` for a repeated row. The CHW transpose has shape
`[3,128,128]` and strides `[1,384,3]`. The empty input has zero rows.
`cat` and `stack` join two inputs along the numbered axis. `column` adds
a `[128,1,1]` operand, `scalar` adds a rank-zero operand, and `where`
uses a U8 mask and a scalar false branch.

| Case | Before (µs) | After (µs) | Speedup | Allocations before → after | Copied bytes | Output bytes written |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense/get` | 0.036 | 0.035 | 1.01× | 3 → 3 | 0 | 0 |
| `dense/slice` | 0.046 | 0.051 | 0.91× | 3 → 3 | 0 | 0 |
| `dense/copy` | 2.522 | 2.504 | 1.01× | 5 → 5 | 196,608 | 196,608 |
| `dense/cat0` | 176.492 | 4.967 | 35.54× | 14 → 7 | 393,216 | 393,216 |
| `dense/stack0` | 4.988 | 4.962 | 1.01× | 8 → 7 | 393,216 | 393,216 |
| `dense/add` | 14.730 | 4.140 | 3.56× | 5 → 5 | 0 | 196,608 |
| `dense/select` | 1.828 | 1.902 | 0.96× | 7 → 6 | 98,304 | 98,304 |
| `crop/cat1` | 182.157 | 5.970 | 30.51× | 15 → 11 | 393,216 | 393,216 |
| `crop/stack0` | 69.233 | 6.490 | 10.67× | 10 → 9 | 393,216 | 393,216 |
| `crop/stack1` | 183.359 | 5.965 | 30.74× | 27 → 11 | 393,216 | 393,216 |
| `crop/abs` | 31.591 | 3.586 | 8.81× | 6 → 6 | 0 | 196,608 |
| `crop/add` | 87.430 | 5.015 | 17.43× | 7 → 7 | 0 | 196,608 |
| `crop/compare` | 88.838 | 23.641 | 3.76× | 13 → 13 | 0 | 49,152 |
| `crop/gt_scalar` | 84.866 | 19.665 | 4.32× | 8 → 8 | 0 | 49,152 |
| `crop/scalar` | 87.658 | 3.880 | 22.59× | 13 → 13 | 0 | 196,608 |
| `crop/column` | 87.854 | 3.919 | 22.42× | 13 → 13 | 0 | 196,608 |
| `crop/where` | 145.652 | 17.536 | 8.31× | 18 → 18 | 0 | 196,608 |
| `crop/select` | 1.991 | 1.795 | 1.11× | 7 → 6 | 98,304 | 98,304 |
| `transpose/copy` | 69.636 | 35.230 | 1.98× | 6 → 6 | 196,608 | 196,608 |
| `transpose/stack0` | 131.774 | 87.413 | 1.51× | 10 → 9 | 393,216 | 393,216 |
| `transpose/add` | 80.907 | 19.286 | 4.20× | 7 → 7 | 0 | 196,608 |
| `broadcast/stack0` | 71.610 | 6.180 | 11.59× | 10 → 9 | 393,216 | 393,216 |
| `broadcast/column` | 87.284 | 3.939 | 22.16× | 13 → 13 | 0 | 196,608 |
| `empty/stack1` | 0.307 | 0.073 | 4.20× | 21 → 7 | 0 | 0 |

The shared traversal computes the longest suffix with a constant element
stride. A unit stride allows a bulk copy, zero repeats one element, and
other strides use a stepped loop. Concatenation stops runs at each outer
prefix of the join axis. Stacking uses the same prefix without allocating
singleton views. Elementwise operations use the shortest compatible suffix
across all operands.

The full run showed a few nanoseconds of variation for view creation.
Alternating the saved binaries twice each on logical CPU 2 gave 46.3–46.5 ns
before and 45.9–46.0 ns after for the dense slice. These runs do not show a
consistent change in slicing speed.

## Broadcast matrix multiplication

The previous CPU dispatch always returned a result or an error. Its outer
fallback that materialized both inputs and stacked individual products was
unreachable. Irregular batches actually went through a sequential loop over
offsets in the linear algebra backend. That loop already wrote into one
output buffer.

The new descriptor folds trailing axes with shared right-hand weights and
adjacent left-hand rows. For interleaved or partially broadcast inputs it
computes offsets from the remaining batch coordinates. Independent products
can write directly to disjoint regions in parallel. Reductions keep their
original order. Small irregular products require 32K units of aggregate
`m × n × k` work per worker to parallelize. The regular threshold stays
at 16K. In the BF16 case below the earlier 16K trial took 33 µs with four
threads versus 21.5 µs with one.

The F32 case names give batch count and square matrix size. Multi-axis cases
multiply `[8,1,8,k]` by `[1,4,k,8]`. BF16 and F16 with depth above 512
retain F32 accumulation through promotion.

| Case | Before (µs) | After (µs) | Speedup | Allocations before → after | Copied bytes | Output bytes written |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `matmul/dense/128x32` | 21.100 | 20.587 | 1.02× | 148 → 136 | 0 | 524,288 |
| `matmul/broadcast/128x32` | 18.592 | 18.243 | 1.02× | 24 → 15 | 0 | 524,288 |
| `matmul/transpose/128x32` | 27.243 | 27.062 | 1.01× | 276 → 264 | 0 | 524,288 |
| `matmul/strided/128x32` | 21.193 | 20.700 | 1.02× | 148 → 136 | 0 | 524,288 |
| `matmul/irregular/512x8` | 60.293 | 21.841 | 2.76× | 538 → 520 | 0 | 131,072 |
| `matmul/irregular/128x32` | 71.308 | 20.655 | 3.45× | 154 → 136 | 0 | 524,288 |
| `matmul/partial-broadcast/128x32` | 67.989 | 19.468 | 3.49× | 92 → 75 | 0 | 524,288 |
| `matmul/irregular/4x256` | 271.680 | 232.946 | 1.17× | 43 → 24 | 0 | 1,048,576 |
| `matmul/multi-axis/BF16-k32` | 22.312 | 22.082 | 1.01× | 79 → 67 | 0 | 4,096 |
| `matmul/multi-axis/F16-k32` | 15.178 | 14.998 | 1.01× | 55 → 49 | 0 | 4,096 |
| `matmul/multi-axis/F16-k513` | 182.172 | 173.020 | 1.05× | 79 → 67 | 0 | 4,096 |
| `matmul/multi-axis/F32-k0` | 0.351 | 0.270 | 1.30× | 20 → 14 | 0 | 8,192 |

## Decoded CIFAR-10

```bash
maturin develop --release -j 12
.venv/bin/python bench/compare_cifar10_torchvision_rivet_decoded.py --offline --batch 128 --workers 4 --epochs 3
.venv/bin/python bench/compare_cifar10_torchvision_rivet_decoded.py --offline --batch 128 --worker-sweep --epochs 3
```

The four-worker Normalize → CHW rates were 1,321,618, 1,335,817 and
1,338,951 img/s before and 1,298,281, 1,340,555 and 1,336,602 img/s after.
The mean changed by −0.52% and the median by +0.06%. The specialized
image kernels were unchanged. A single worker sweep per build gave these
steady rates in img/s. The ToTensor → Normalize path with zero or one
worker benefits from faster strided stacking.

| Workers | Normalize → CHW before | After | ToTensor → Normalize before | After |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 281,689 | 281,419 | 79,683 | 293,754 |
| 1 | 489,564 | 498,541 | 77,984 | 264,951 |
| 2 | 772,619 | 755,663 | 610,058 | 610,911 |
| 4 | 1,342,505 | 1,340,250 | 992,947 | 997,454 |
| 8 | 1,379,284 | 1,376,072 | 1,356,252 | 1,370,652 |
| 16 | 1,313,611 | 1,327,412 | 1,297,095 | 1,310,205 |
