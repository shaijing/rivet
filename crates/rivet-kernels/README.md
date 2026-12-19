# rivet-kernels

Numerical CPU kernels for contiguous slices. The caller supplies typed input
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
`rivet-blas-sys` feature for LAPACK. The low-level APIs expect matching
slice lengths, layouts and valid axis indices. Use the tensor API for
shape inference and validation of user input.

## Host kernel audit

| Area | Implementation and ownership |
| --- | --- |
| Scalar math and reductions | Shared float functions, reduction elements, SIMD extrema and integer arithmetic live here. Statistics use dense slice reductions. |
| Ordering | Selection, quantiles and comparisons share one implementation. Top-k can use a bounded index heap. The caller can reuse the index workspace across lanes and calls. |
| Indexing and masks | Dense gather and scatter helpers, mask compaction, one-hot encoding and count accumulation write into caller-owned outputs. Core resolves slicing, broadcasting, signed index rules and dynamic lengths. |
| Spatial | Resize, grid sampling, adaptive pooling and folding share slice implementations with the host reference path. Output iteration follows the requested channel layout. |
| Linear algebra and transforms | Dense LAPACK calls, contractions and FFT plans live here. Factorization may need a writable matrix copy. FFT lanes reuse scratch space. Core retains layout-aware BLAS adapters and in-place operations. |
| Sequences | Lengths-to-mask and padded batches write slices. Contiguous trailing dimensions use block copies. |
| Sampling and quantization | Core handles generator state, options and dtype dispatch. Slice kernels compute samples and quantized values. |
| Host storage | Allocation, access to strided operands, construction, mutation and reference comparisons remain in core and host. These operations require ownership or layout information beyond dense slices. |

## Adding a CPU custom call

Implement the slice operation here and adapt its typed arguments in
[the dense adapter](../rivet-core/src/backend/xla/dense.rs). Reuse an
existing adapter when the parameter and output conventions match.
Declare the adapter in `define_ops!`, for example
`lowering(HostFfi kernel(Ordering))`. The declaration supplies the
versioned symbol and CPU registration. A policy that can enter Host FFI
requires an adapter, including conditional policies.

[The handler](../rivet-core/src/backend/xla/host_ffi.rs) validates the
call and buffer ranges before borrowing the inputs and initializing the
output slices. It writes directly into PJRT results. Parameter decoding,
index conversion, dynamic cardinality checks and numerical workspaces
can still require auxiliary storage. Inspect the adapter name via
`HostFfiRegistration::all()` in Rust or
`rivet.Tensor.op_info("topk")["host_kernel"]` in Python. A registered
adapter may only run for specific dtypes or execution modes.

## Testing and measuring

```sh
cargo test -j 8 -p rivet-kernels --tests --features rivet-blas-sys
cargo bench -j 8 -p rivet-kernels --bench dense
```

The Criterion suite measures affine maps, mask compaction, top-8 selection
and variance at two sizes. Serial affine and scalar compaction loops provide
local comparison points. Inputs and final output buffers are allocated
outside the timed loops. The benchmark runs without PJRT or Python.
Use the same CPU and Rayon thread count when comparing revisions.
Large affine maps split into contiguous chunks outside Rayon workers.
Mask compaction selects AVX2 at runtime on supported x86-64 CPUs and
uses a scalar fallback for short inputs, tails and other CPUs.
