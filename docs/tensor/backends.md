# Tensor padding, masking and backend capabilities

## CUDA tensors

Enable `nvidia-cuda` for Rust or build the Python extension with
`maturin develop -j 12 --features nvidia-cuda`. See the
[CUDA build requirements](../autograd/cuda_runtime.md).
The examples require a CUDA device, NVRTC and cuBLAS.

```rust
use rivet_core::{Device, Tensor};

fn main() -> rivet_core::Result<()> {
    let gpu = Device::cuda(0)?;
    let x = Tensor::from_slice(&[1f32, 2., 3., 4.], [2, 2], &gpu)?;
    let gram = x.matmul(&x.t()?)?;
    assert_eq!(gram.cpu()?.to_vec::<f32>()?, [5., 11., 11., 25.]);
    Ok(())
}
```

```python
from rivet import Tensor

x = Tensor([[1., 2.], [3., 4.]], dtype="float32", device="cuda:0").require_grad()
loss = x.square().sum()
loss.backward()
assert x.grad.device == "cuda:0"
assert x.grad.cpu().numpy().tolist() == [[2., 4.], [6., 8.]]
```

`cuda` selects ordinal zero. `cuda:N` selects a visible device. The logical
location includes the ordinal and is independent of stream identity.
Device names and `Tensor.cuda()` reuse a process-wide stream and kernel
cache per ordinal. Synchronization on that stream also waits for other
work submitted to it. Use Rust `Device::cuda` or an explicit `CudaDevice`
when an independent stream is needed.
`x.cuda()` and `x.cpu()` use `to_device`. On the same device this preserves
storage and layout. Use `copy_to` for independent contiguous storage. CPU
and CUDA operands in a binary operation must be moved to a common device
explicitly. A differentiable transfer copies the gradient back to its source.

CUDA storage supports the same nine element types as CPU storage. These are
U8, U32, I16, I32, I64, BF16, F16, F32 and F64. All support zeros, ones,
uploads, downloads, stream copies and strided views. Rust `to_dtype` and
Python `astype` convert between these types on the device. For example,
`x.cuda().astype("float32")` can convert an integer tensor before computation.

CUDA `where_cond` selects between all nine storage types using a U8 mask.
It supports broadcasting and strided inputs. CUDA `flip` reverses axes for
all nine types, including strided views with up to 32 axes.

CUDA F32/F64 linear algebra uses cuBLAS for matrix and vector products,
including `addmm`, `addmv`, `addr`, `gram`, the batched variants, and the
scalar `dot` and norm reductions. Ordinary tensors use cuFFT for `fft`,
`fft_complex`, `ifft`, `rfft`, `irfft` and `stft`. Spectral packing and
cropping stay on the device.

CUDA also supports typed constant padding, concatenation and stack, including
strided inputs. Softmax, masked softmax, log softmax and log-sum-exp use
existing CUDA tensor operations. Common trigonometric and activation
functions use cuda-oxide kernels.

CUDA F32 and F64 forward operations also include checked indexing, stable
sorting, scans, convolutions, pooling, interpolation, and matrix decompositions.
Convolutions use window views and cuBLAS. Index bounds checks return a
small status buffer to the host. Advanced indexing can stage index metadata,
and matrix factorizations use host scalar decisions for pivots and convergence.
Factories use Rivet's shared host generator or range construction and upload
the resulting data. The CUDA sparse solve materializes a dense matrix and
therefore uses quadratic storage.

To audit forward declarations against the CPU registry, run
`cargo run -p rivet-core --features nvidia-cuda --example cuda_op_coverage`.
This query counts registered operations. Numerical accuracy, gradient support,
and performance require independent tests.

CUDA eager arithmetic and automatic differentiation use F32 and F64.
The Rust and Python APIs
share the same operator registry. Use `x.supports("exp")` and
`x.supports_backward("exp")` to query the current device.

- Arithmetic supports tensor and scalar operands, broadcasting, absolute
  value, negation, pairwise minimum and maximum, dot and matrix products.
- Elementwise operations include exp, expm1, log, log1p, sqrt, reciprocal,
  reciprocal square root, floor, ceil, truncation, sign and ties-to-even rounding.
- Comparisons return U8 device masks. Use them with `where_cond` or cast
  them to floating point. Argmin and argmax produce I64 device indices.
  Both output types support strided views and explicit copies to CPU.
- Sum, mean, min and max accept multiple axes. Extreme reductions propagate
  NaNs. Index reductions return the first selected position. The gradient
  splits evenly across tied extrema, including tied NaNs.

Strided kernels accept up to 32 axes. Unsupported operations return errors. Use `cpu()` before accessing
host data via NumPy, DLPack or Rust slices. For a tracked value use
`detach().cpu()` before exporting it. The low-level Rust `storage_base_ptr()`
returns null for CUDA allocations.

See the [Rust](../../crates/rivet-core/tests/cuda_runtime.rs) and
[Python](../../tests/cuda/test_tensor_device.py) device tests.

## Masked values

A mask is a `uint8` tensor. Every nonzero byte selects the fill value.
The input and mask broadcast over their trailing axes to a common shape.
The result has the input's dtype and owns contiguous storage. Internally,
`mask_fill` uses `where_cond` with one broadcast scalar. The fill never
needs an input-sized temporary tensor.

```python
from rivet import Tensor

x = Tensor([[1, 2, 3]], dtype="int64")
mask = Tensor([[0], [2]], dtype="uint8")
y = x.mask_fill(mask, -1)
assert y.numpy().tolist() == [[1, 2, 3], [-1, -1, -1]]
```

```rust
use rivet_core::{BackendOp, DType, Device, PadMode, Tensor};

fn main() -> rivet_core::Result<()> {
    let cpu = Device::Cpu;
    let x = Tensor::from_slice(&[1i64, 2, 3], (1, 3), &cpu)?;
    let mask = Tensor::from_slice(&[0u8, 2], (2, 1), &cpu)?;
    let y = x.mask_fill(&mask, -1i64)?;
    assert_eq!(y.to_vec::<i64>()?, [1, 2, 3, -1, -1, -1]);
    let mirrored = x.pad(&[(1, 2)], PadMode::Reflect)?;
    assert_eq!(mirrored.to_vec::<i64>()?, [2, 1, 2, 3, 2, 1]);
    let filled = x.pad_constant(&[(1, 1)], -4i64)?;
    assert_eq!(filled.to_vec::<i64>()?, [-4, 1, 2, 3, -4]);
    assert!(cpu.supports(BackendOp::Matmul, DType::F32));
    let copy = y.copy_to(&cpu)?;
    copy.synchronize()?;
    assert!(!copy.same_storage(&y));
    Ok(())
}
```

Rust requires the fill value to have the exact data dtype. Python converts
the scalar once, using integer extraction for integer tensors. Out-of-range
integers raise `OverflowError`. An incompatible mask shape or dtype raises
`ValueError`. Compatible broadcasts with a zero-length axis stay empty.

## Padding

Each pair gives the widths before and after one axis. Supply pairs in axis
order, starting with the first axis you want to pad and including every
axis after it. Omitted leading axes have zero padding. For an HWC image,
use `[(top, bottom), (left, right), (0, 0)]` to preserve the channels.

| Rust | Python | Output for the row `[1, 2, 3]` |
| --- | --- | --- |
| `x.pad(&[(1, 2)], PadMode::Zero)?` | `x.pad([(1, 2)])` | `[0, 1, 2, 3, 0, 0]` |
| `x.pad_constant(&[(1, 2)], -4i64)?` | `x.pad([(1, 2)], value=-4)` | `[-4, 1, 2, 3, -4, -4]` |
| `x.pad(&[(1, 2)], PadMode::Edge)?` | `x.pad([(1, 2)], "edge")` | `[1, 1, 2, 3, 3, 3]` |
| `x.pad(&[(1, 2)], PadMode::Reflect)?` | `x.pad([(1, 2)], "reflect")` | `[2, 1, 2, 3, 2, 1]` |
| `x.pad(&[(1, 2)], PadMode::Circular)?` | `x.pad([(1, 2)], "circular")` | `[3, 1, 2, 3, 1, 2]` |

Python also exposes `pad_constant(padding, value)` and accepts `mode="zero"`
for zero padding. Only `mode="constant"` accepts an explicit value.

- An empty list or all-zero widths preserve the original storage and strides.
  More pairs than axes are invalid, even if the extra pairs are zero.
- Constant padding can populate an empty axis. Edge padding can extend a
  nonempty axis by any representable width. Reflection excludes endpoints,
  so each side must be smaller than the original axis length.
- Circular padding wraps around a nonempty axis. Either width may span
  multiple periods. Edge padding corresponds to PyTorch's `replicate`.
- Zero-length axes left untouched keep the result empty. A scalar accepts
  only an empty list. Shape and allocation overflow are checked.
- The single-axis helpers `pad_with_zeros(dim, left, right)` and
  `pad_with_same(dim, left, right)` remain available. The latter preserves
  its original rule that any nonzero edge padding requires a nonempty tensor.
- For a batch of variable-sized samples, use [stack_padded](parity.md).
  It writes trailing gaps while stacking in one allocation.

For CPU F32 and F64, [padding gradients](../autograd/padding.md) crop constant
borders and add contributions from repeated positions in the other modes.

## Device contract

CPU is the default device. The capability query checks the data dtype on
the selected device. Shape compatibility, index dtype, auxiliary masks and memory
limits are checked by the operation itself.

```python
from rivet import Tensor

x = Tensor.ones((2, 3), dtype="int32").transpose(0, 1)
assert x.supports("pad")
assert not x.supports("matmul")
assert x.supports("matmul", dtype="float32")
assert x.to_device("cpu").same_storage(x)
y = x.copy_to("cpu")
y.synchronize()
assert y.is_contiguous() and not y.same_storage(x)
```

| Rust `BackendOp` | Python operation key | CPU data types |
| --- | --- | --- |
| `Copy`, `Cast` | `copy`, `cast` | All nine scalar types |
| `IndexSelect`, `Sum` | `index_select`, `sum` | All nine scalar types |
| `MaskFill`, `Pad` | `mask_fill`, `pad` | All nine scalar types |
| `Matmul`, `LogSumExp` | `matmul`, `log_sum_exp` | F16, BF16, F32, F64 |

The [device catalogue](../../crates/rivet-core/src/ops/device.rs) generates the
[BackendOp API](../../crates/rivet-core/src/ops/registry.rs). The catalogue and
[CPU dispatch](../../crates/rivet-core/src/cpu_backend/device.rs) also cover
the [tensor processing operations](parity.md). Use the lower-case
Python method names in `supports`. The logical operators and `any/all`
require U8 inputs. One-hot queries check the integer label dtype. Floating
math such as `sqrt` accepts all four floating dtypes, while `outer` and
`norm_l1` support F32 and F64. Queries for `mask_select` and `where_cond`
refer to the data dtype. Their masks must still be U8.

[Ordering](ordering.md) and [indexed reads and updates](advanced.md)
support all nine numeric data types. [Random generation](sampling.md)
uses floating types for uniform and normal draws, integer types for
`randint` and I64 output for `randperm`. [Sequence lengths and dense
category labels](data.md) must be integers. For
[probability functions](numerics.md) and masked softmax, query the
floating data dtype. Bitwise operations require integers.

A known operation with an unsupported dtype returns `false` from the query.
Unknown names return `Error::UnknownBackendOp` in Rust parsing and
`ValueError` in Python. Python also rejects unavailable device names.
A failed operation returns its own typed error, such as
`UnsupportedMatmulDType`, `UnsupportedDTypeForOp` or `DeviceMismatch`.

## Adding a backend

1. Implement allocation, capability queries and synchronization on
   [BackendDevice](../../crates/rivet-core/src/backend.rs). The default query
   reports no capabilities. Synchronization must surface deferred errors.
   CPU completes work synchronously.
2. Implement [BackendStorage](../../crates/rivet-core/src/backend.rs) for
   the concrete allocation. `try_clone` preserves the entire allocation for
   `Tensor::copy`. A successful `copy_to` copies only the logical view in
   row-major order, with independent destination storage. Explicitly
   unsupported copy and synchronization hooks return
   `UnsupportedBackendOperation`.
3. Add explicit variants and dispatch in [Device](../../crates/rivet-core/src/device.rs)
   and [Storage](../../crates/rivet-core/src/storage.rs). Each source and target
   combination needs a transport or an explicit unsupported-operation error.
   Same-device `to_device` retains the handle. Cross-device `to_device` and
   every `copy_to` use the transfer path. Keep CPU dispatch statically typed.
4. Register the device in the [conformance suite](../../crates/rivet-core/tests/backend_conformance.rs).
   It checks views, copy ownership, casts, indexing, reductions, products,
   capabilities, special floating-point values and empty reductions.
   [Python tests](../../tests/tensor/test_tensor_backend.py) compare the bindings with
   NumPy, including offset, broadcast and overlapping inputs.

## Batch copies and execution

`Tensor::copy_many_to(&tensors, &Device::Cpu)` and
`Tensor.copy_many_to(tensors, device="cpu")` copy logical values in order.
Every result owns an independent contiguous allocation, including repeated
inputs. Python releases the GIL once for the batch. CPU copies complete
before return. Empty batches produce an empty list.

CUDA copies use the destination stream and protect source storage until
the read completes. Call `synchronize()` to wait for queued work.
Current capability queries only advertise implemented operations. A
successful dtype check still requires valid shapes and options. For example,
integer interpolation supports nearest sampling, while linear sampling
requires floating data.
