## Feature design

- Implement every new feature in full in the Rust layer and expose it through
  the public Rust API.
- In the same change, expose the full feature through PyO3 bindings in the
  public Python API. The bindings must delegate to the Rust implementation
  so both APIs provide the same capabilities and behavior.

## Build scope

Do not run unscoped Cargo commands from the workspace root for a full build.
Prefer targeting the crate and target needed for the task, for example:

```bash
cargo check -j 12 -p rivet-core --lib
cargo test -j 12 -p rivet-data --lib
```

Avoid `--all-targets` and `--examples` unless the task specifically requires
building or testing examples.

## PyO3 / Python extension

For the PyO3 project, prefer using maturin rather than invoking Cargo directly.
The Python extension is configured in `pyproject.toml`; typical commands are:

```bash
maturin develop -j 12
maturin build -j 12
```

```bash
# Debug editable install
maturin develop -j 12

# Release editable install (use this for benchmarks)
maturin develop --release -j 12
```

## Tensor / vision hot-kernel performance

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

### CIFAR-10 decoded benchmark reference

Build with `maturin develop --release -j 12` and run:

```bash
.venv/bin/python bench/compare_cifar10_torchvision_rivet_decoded.py \
  --offline --batch 128 --workers 4 --epochs 3
```

On 2026-12-07, five offline Release runs of the implementation committed as
`4145456` with Rust `1.99.1` produced steady throughput of `1,238,853`,
`1,254,074`, `1,248,034`, `1,247,516`, and `1,245,610` img/s. The
arithmetic mean was **1,246,817 img/s**, the median was **1,247,516 img/s**,
and the range was **1,238,853–1,254,074 img/s**. The historical mean was
1,124,138 img/s at `b323e8f` on 2026-11-26.

The reference measures `Normalize().hwc_to_chw()`. Steady throughput uses
epochs 2 and 3. Rerun several times on the same machine to establish a
comparison baseline when the environment changes.

### Multi-worker regression check

For changes to worker scheduling, batching, or image conversion placement, run:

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


# References
pytorch: /home/lingyu/ws/gitWS/pytorch
jax: /home/lingyu/ws/gitWS/jax
candle: /home/lingyu/ws/rustWS/candle
burn: /home/lingyu/ws/rustWS/burn
polars: /home/lingyu/ws/rustWS/polars
tokenizers: /home/lingyu/ws/rustWS/tokenizers
huggingface_hub: /home/lingyu/ws/pyWS/huggingface_hub
datasets: /home/lingyu/ws/pyWS/datasets
