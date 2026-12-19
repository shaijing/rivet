# Development workflow

## Scoped Rust builds

Run Cargo from the workspace root with an explicit package and target.
Use `--all-targets` or `--examples` only when the task requires that scope.

```bash
cargo check -j 12 -p rivet-core --lib
cargo test -j 12 -p rivet-data --lib
```

## Python extension

Use maturin with the configuration in `pyproject.toml`. Choose the command
that matches the task.

```bash
# Editable development install
maturin develop -j 12

# Build a wheel
maturin build -j 12

# Editable Release install for benchmarks
maturin develop --release -j 12
```

See [Tensor and vision performance checks](perf/vision-regression.md) for
the CIFAR-10 benchmark and worker sweep.

## Rust imports

- Use `crate::` for imports and re-exports within the current crate, including
  tests. Avoid `use super::` and `use self::`. In macro expansions, use
  `$crate::` to refer to the defining crate.
- Import other workspace crates by their Rust dependency names, such as
  `rivet_pjrt::` and `rivet_kernels::`. Declare direct dependencies in the
  consuming crate's `Cargo.toml`. Avoid crate aliases and indirect paths
  such as `rivet_core::kernels::`. Preserve existing public re-exports.
- Group file-level imports in the order below. Separate groups with a blank
  line, omit empty groups, and let rustfmt sort within each group. Keep
  attributes and comments attached to the imports they qualify.

1. Standard library (`std`, `core`, `alloc`)
2. Third-party dependencies
3. Rivet workspace dependencies (`rivet_*`)
4. Current crate (`crate::`)

```rust
use std::sync::Arc;

use half::f16;

use rivet_kernels::buffer::BufferRef;
use rivet_pjrt::PjrtBuffer;

use crate::tensor::Tensor;
```

Run `.venv/bin/python -m pytest -q tests/test_crate_boundaries.py` to check
crate boundaries and import grouping.

## Local reference repositories

- `pytorch` — `/home/lingyu/ws/gitWS/pytorch`
- `jax` — `/home/lingyu/ws/gitWS/jax`
- `candle` — `/home/lingyu/ws/rustWS/candle`
- `burn` — `/home/lingyu/ws/rustWS/burn`
- `polars` — `/home/lingyu/ws/rustWS/polars`
- `tokenizers` — `/home/lingyu/ws/rustWS/tokenizers`
- `huggingface_hub` — `/home/lingyu/ws/pyWS/huggingface_hub`
- `datasets` — `/home/lingyu/ws/pyWS/datasets`
