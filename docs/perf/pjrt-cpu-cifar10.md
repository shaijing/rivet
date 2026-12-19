# PJRT CPU submission and synchronization on decoded CIFAR-10

Measured on `1d9aa96` with an Intel Core Ultra 7 270K Plus, CPython 3.13
and a release build with CUDA support, targeting the CPU. Each epoch processes
50,000 images in 390 batches of 128 and one batch of 80. The loader uses
four workers and two prefetched device batches.

**The largest avoidable cost observed was compiling a new scalar XOR for
each new epoch.** At depth four this cost about 9–10 ms per epoch. Each
image batch submitted exactly one PJRT execution. Waiting for its result
accounted for most of the consumer's time and included outstanding computation.

## Automatic Vision pipeline

Both the benchmark and the profiler build a standard Vision pipeline.
Rivet handles batching, RNG state generation and compilation for eligible
operations. The profiler measures time to receive batches from the loader.
When prefetch is enabled, preparation and dispatch can run on a producer
thread, so the consumer cannot isolate their duration or count all PJRT
calls with a thread-local counter. Use the Rust test
`batch_streams_share_one_program_across_epoch_seed_and_key_changes`
to check reuse of the compiled stream program.

## Historical explicit JIT measurements

The measurements below used the previous benchmark that compiled a
separate Python preprocessing function. It called `batch_states_many`
once for both transforms and reported RNG timings separately.
A release run with `--depths 4 --fresh-epochs` measured five new epochs
after two warmups. The table reports medians. RNG time covers preparation
and submission. The epoch timer includes consumption of the generated states.

| Pipeline | RNG ms/epoch | RNG submits/epoch | Primitive misses/epoch | Images/s |
|---|---:|---:|---:|---:|
| Normalize → CHW | 0.039 | 1 | 0 | 1,511,270 |
| ToTensor → Normalize | 0.038 | 1 | 0 | 1,075,757 |

In a separate three-epoch decoded benchmark at batch 128 with four
workers, the mean throughput over epochs two and three was as follows.
The Host column uses the worker sweep without device transfer. CPU and
CUDA used an explicit JIT with four batches in flight. These measurements
include different transfer costs.

| Pipeline | Host images/s | XLA CPU images/s | CUDA images/s |
|---|---:|---:|---:|
| Normalize → CHW | 1,316,194 | 1,452,357 | 2,368,124 |
| ToTensor → Normalize | 1,213,343 | 1,049,110 | 2,422,940 |

## Measure the current loader

Run each dispatch setting in a new process. The CPU client fixes dispatch
mode on first use. The profiler shares the pipeline builder with the
decoded comparison benchmark. It warms up twice and takes five measurements.

```bash
source .venv/bin/activate
maturin develop --release --features cuda-13 -j 12
python bench/profile_cifar10_pjrt.py --offline
python bench/profile_cifar10_pjrt.py --offline --depths 4 --fresh-epochs
python bench/profile_cifar10_pjrt.py --offline --depths 1 4 --dispatch sync
python bench/profile_cifar10_pjrt.py --offline --depths 1 4 --device-prefetch 0
python bench/compare_cifar10_torchvision_rivet_decoded.py --offline --batch 128 --workers 4 --epochs 3 --device cpu
```

Time columns are independent medians of epoch means in µs/batch. They may
not sum to the median total. The timer includes setup, the short batch,
draining outstanding results and loader shutdown. Timing calls and readiness probes add some
overhead. `other` includes probes, checks, queue management and cleanup.
`ready_pct` samples the oldest image just before waiting, excluding the
final drain. Pool hits and misses are process-wide deltas for the full epoch.

## Original audit at `1d9aa96`

### Epoch preparation

The default audit rotates through warmed epoch keys so each queue depth
sees the same keys. With `--fresh-epochs`, every pass uses a new key.
The two modes generate different random decisions. Neither caches results.

| Pipeline at depth 4 | Key | RNG setup ms/epoch | Primitive misses/epoch | Images/s |
|---|---|---:|---:|---:|
| Normalize → CHW | Warm | 0.08 | 0 | 1,519,205 |
| Normalize → CHW | Fresh | 10.01 | 1 | 1,118,559 |
| ToTensor → Normalize | Warm | 0.10 | 0 | 1,060,365 |
| ToTensor → Normalize | Fresh | 8.96 | 1 | 890,515 |

RNG setup includes ID construction and submitting both random streams.
It counts ten eager executions per epoch, outside the 391 image executions.
Any unfinished work can overlap with later phases.
[SampleContext::batch_states](../../crates/rivet-vision/src/pipeline/op/context.rs)
mixes sample IDs, the epoch-dependent transform seed and a fixed operator
key. [The primitive cache](../../crates/rivet-core/src/backend/xla/primitive.rs)
includes the scalar bits. In a separate HLO dump, changing only the epoch
generated a new broadcast XOR module with a different I64 constant.
The first transform missed once per new epoch, the second reused that
seed and replaying an earlier epoch produced no misses.

The standard comparison starts both pipelines at epoch zero. The second
pipeline can reuse the first pipeline's compiled seed operations. Its
three-epoch run measured 1,133,902 and 1,036,325 images/s respectively.
Use fresh keys on both paths to estimate training with changing epochs.

### Per-batch critical path

Warm keys, async dispatch, depth four. Times are measured on the consumer.

| Phase (µs/batch) | Normalize → CHW | ToTensor → Normalize |
|---|---:|---:|
| Receive batch | 2.09 | 4.11 |
| Build row index tensor | 3.01 | 5.99 |
| Python JIT call through return | 6.53 | 9.67 |
| Wait for oldest image | 67.99 | 96.33 |
| Wait for its labels | 0.11 | 0.13 |
| Final drain amortized | 0.61 | 0.91 |
| Total including setup and other work | 84.17 | 120.60 |

[The Python binding](../../crates/rivet-python/src/tensor/ir/xla.rs)
checks readiness and releases the GIL for pending results. The benchmark
waits on individual producers. It does not issue a device-wide barrier.
[Dispatch](../../crates/rivet-pjrt/src/lib.rs) tracks the execution fence.
Empty-output programs wait immediately and runtime-checked programs read
back a status. Neither path ran in this image graph. The CPU destination
pool recorded 391 hits and zero misses per warmed epoch.

For a lower-level check, a separate instrumented release build accumulated
thread-local monotonic timings inside `run_refs` and `dispatch`. These
diagnostic timers are absent from the normal build. In the same probe,
the two Python JIT calls took 6.70 and 9.79 µs per batch respectively.

| Native phase (µs/batch) | Normalize → CHW | ToTensor → Normalize |
|---|---:|---:|
| Validate and prepare inputs | 0.07 | 0.11 |
| Obtain destination | 0.05 | 0.07 |
| LoadedExecutable::execute | 3.96 | 5.45 |
| Unpack execution and track fence | 0.09 | 0.10 |
| Validate and wrap outputs | 0.17 | 0.25 |
| Total inside run_refs through output wrapping | 4.33 | 5.98 |

Synchronous dispatch moved the work into `execute`, raising it to 89.10
and 118.40 µs. The Python image wait fell to about 0.06 µs. An async
image wait includes computation and scheduling, so removing the wait from
the timer would overstate completed throughput.

### Decisions

| Warm dispatch | Normalize → CHW img/s | ToTensor → Normalize img/s |
|---|---:|---:|
| Async depth 1 | 1,346,889 | 956,669 |
| Async depth 2 | 1,537,467 | 1,055,933 |
| Async depth 4 | 1,519,205 | 1,060,365 |
| Async depth 8 | 1,532,912 | 1,062,725 |
| Sync depth 4 | 1,296,671 | 995,384 |

- Prioritize passing the epoch seed as a runtime I64 operand and sharing
  the prefix of the two stream derivations. Verify the exact stream bits
  and zero additional primitive misses across new epochs.
- Keep bounded async dispatch. Depths 2–8 were close in both forward and
  reverse sweeps. At depth four disabling prefetch yielded 1,547,357 and
  1,053,187 images/s. These runs do not establish a consistent gain from
  prefetch alone.
- Prebuilding row offsets reduced index creation to under 0.1 µs but
  throughput changed in opposite directions across pipelines. The scalar
  here indexes the epoch state arrays. It is separate from the physical
  storage offset.
- Preserve completion and error checks. Further steady-state work should
  profile the fused CPU image loop before changing fence management.
