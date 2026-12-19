# rivet-kernels

Numerical CPU kernels for slices and checked strided views. The caller supplies typed input
and output slices, validated dimensions, axis information and any reusable
workspace. Use the crate directly or through `rivet_core::kernels`.

```rust
use rivet_kernels::arithmetic::affine;

let mut y = [0i32; 3];
affine(&[1, 2, 3], 3, 5, &mut y);
assert_eq!(y, [8, 11, 14]);
```

The crate uses scalar metadata and errors from `rivet-host`. It has no
dependency on `rivet-core`, PJRT or the compiler. Enable the
`rivet-blas-sys` feature for BLAS and LAPACK. The low-level APIs expect matching
slice lengths, layouts and valid axis indices. Use the tensor API for
shape inference and validation of user input.

## Production call paths

A built-in tensor operation with a lowering goes through the same
[compiled primitive](../rivet-core/src/backend/xla/primitive.rs) in eager
execution and uses the same lowering in JIT graphs. Each `define_ops!`
declaration specifies its dtype capabilities. Matrix factorizations and optional
CPU slice adapters share the [vendor FFI registry](../rivet-core/src/backend/xla/vendor_ffi.rs). An unsupported lowering cannot fall
back to a slice kernel.

| Entry in rivet-core | Responsibility at the crate boundary |
| --- | --- |
| [Construction](../rivet-core/src/tensor/ops/construction.rs), [factories](../rivet-core/src/tensor/ops/factories.rs) and [linear](../rivet-core/src/tensor/ops/linear.rs) | Core chooses the result shape, dtype and device. [factory](src/factory.rs) builds ranges, spaced values, identity matrices, triangular masks and diagonals. |
| [Masks](../rivet-core/src/tensor/ops/masks.rs) and [counts](../rivet-core/src/tensor/ops/counts.rs) | Dynamic shape preparation uses `mask::count_hits` and `counts::unique_len`. PJRT computes the compiled tensor result. |
| [Advanced indexing](../rivet-core/src/tensor/ops/advanced.rs) | Core resolves coordinates and checks signed indices. `indexing::gather_offsets` reads the resulting offsets. |
| [Exclusive writes](../rivet-core/src/tensor/ops/linalg/mutation/mod.rs) | Core borrows tensor storage and checks exclusive access. [Blas](src/linalg/api.rs) accepts checked strided inputs and writes directly into slices or `BufferMut`. The scalar Givens constructor also calls this crate. |
| [CPU vendor calls](../rivet-core/src/backend/xla/lapack.rs) | Core validates PJRT descriptors and aliasing. [LAPACK](src/lapack.rs) owns native calls, writable copies, pivots and work arrays for LU, QR, SVD and symmetric eigendecomposition. [Failure diagnostics](../rivet-core/src/backend/xla/diagnostic.rs) can recover a singular pivot or failed minor after a device check fails. |
| [Host storage](../rivet-host/README.md) | `rivet-host` owns allocation, scalar conversion, layout iteration, logical copying and materialization. Core owns PJRT placement and the tensor borrow. |

The public slice algorithms for arithmetic, statistics, ordering, masks,
spatial operations, contractions, FFT, sequence padding, sampling and
quantization remain independently callable. They have no Tensor dispatch
entry. The dependency check in [test_crate_boundaries.py](../../tests/test_crate_boundaries.py)
checks the workspace graph including optional and build dependencies.

## Reusable scratch

Keep a `Workspace<T>` per caller or worker. `reset` reinitializes the entire
requested length and `copy_from_slice` prepares a writable copy. Both reuse
capacity. Ordering and sampling accept caller-owned scratch. FFT plans own
their lane buffers. LAPACK handlers allocate scratch per invocation and use
the result buffer directly for tall QR and symmetric eigendecomposition.

```rust
use rivet_kernels::{Workspace, ordering::quantiles};

let mut scratch = Workspace::new();
let mut median = [0.0];
quantiles(&[5, 2, 3], 3, 1, 0.5, &mut median, &mut scratch);
assert_eq!(median, [3.0]);
```

## Testing and measuring

```sh
cargo test -j 8 -p rivet-kernels --tests --features rivet-blas-sys
cargo bench -j 8 -p rivet-kernels --bench dense --features rivet-blas-sys
```

The Criterion suite measures affine maps, mask compaction, top-8 selection
and variance at two sizes. The layouts group measures transposed copies,
median selection with reused scratch and optional transposed matrix products.
Serial affine and scalar compaction loops provide local comparison points. Inputs and final output buffers are allocated
outside the timed loops. The benchmark runs without PJRT or Python.
Use the same CPU and Rayon thread count when comparing revisions.
Large affine maps split into contiguous chunks outside Rayon workers.
Mask compaction selects AVX2 at runtime on supported x86-64 CPUs and
uses a scalar fallback for short inputs, tails and other CPUs.
