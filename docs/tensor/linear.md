# Tensor diagonals, vector statistics and linear algebra

The [Rust Tensor API](../../crates/rivet-core/src/tensor/linear.rs) implements
the [Python Tensor methods](../../crates/rivet-python/src/tensor/linear.rs).
Rust methods take zero-based axes. Python accepts negative axes.

## Diagonals and triangles

`diagonal(offset=0, dim1=-2, dim2=-1)` keeps the remaining axes in their
original order and appends a diagonal axis. Its stride is the checked sum of
the two input strides. Positive offsets start farther along dim2, negative
offsets farther along dim1. Out-of-range offsets yield an empty shared view.
`trace` sums that axis, returning zero for an empty diagonal. On a matrix,
`diag(offset)` returns the same view. On a vector it constructs a square
matrix with side length `len + abs(offset)` and zeros off the diagonal.

`tril(diagonal=0)` keeps entries where `column - row <= diagonal`.
`triu` keeps entries where `column - row >= diagonal`. Both operate on the
last two axes, independently for each batch. Their U8 **exclusion masks**
contain ones where the corresponding operation writes zeros.

```python
import numpy as np
from rivet import Tensor

x = Tensor.arange(6, dtype="int32").reshape((2, 3))
assert x.diagonal(1).same_storage(x)
np.testing.assert_array_equal(x.diagonal(1).numpy(), [1, 5])
mask = Tensor.triu_mask(x.shape, 1)
np.testing.assert_array_equal(x.triu(1).numpy(), np.where(mask.numpy(), 0, x.numpy()))
```

## Vector statistics

All methods preserve dtype. Use F16, BF16, F32 or F64 for statistics.
`cross` also supports integer dtypes with wrapping arithmetic. Pairwise
operations require matching dtypes and interpret the axis in the broadcast
output. The default Python axis is the last one.

| Python method | Contract |
| --- | --- |
| `vector_norm(dim=-1, p=2, keepdim=False)` | Reduce by a nonnegative p-norm. Zero counts nonzero values and positive infinity takes the maximum magnitude. Empty lanes give zero. |
| `normalize(dim=-1, p=2, eps=1e-12)` | For positive p divide by the larger of the norm and eps. A zero vector stays zero even with eps equal to zero. |
| `cosine_similarity(other, dim=-1, eps=1e-8)` | Apply the epsilon floor separately to each L2 denominator and reduce the normalized dot product. |
| `cross(other, dim=-1)` | Compute a right-handed cross product along an axis of length three. |
| `cov(dim=-1, correction=1)` | Select observations along dim. The last remaining axis indexes variables and earlier axes index batches. A vector yields scalar variance. |

Epsilon must be finite and nonnegative. Normalization uses a scaled F64
norm to avoid overflowing intermediate squares. Covariance centers in F64,
forms a Gram matrix, then divides by the number of observations minus
correction. Use zero for population covariance and one for sample covariance.
Correction must be nonnegative and smaller than the observation count.

```rust
use rivet_core::{Device, Tensor};

fn main() -> rivet_core::Result<()> {
    let x = Tensor::from_slice(&[1f64, 2., 2., 4., 3., 6.], [3, 2], &Device::Cpu)?;
    assert_eq!(x.cov(0, 1)?.to_vec::<f64>()?, [1., 2., 2., 4.]);
    assert_eq!(x.diagonal(0, 0, 1)?.to_vec::<f64>()?, [1., 4.]);
    Ok(())
}
```

## Pure CPU functions in rivet.linalg

The [bindings](../../crates/rivet-python/src/linalg.rs) accept tensors and NumPy
arrays. Array-only calls return read-only arrays. Tensor inputs produce
Tensor results. Scalar helpers `argmax_abs` and `givens_rotation` return a
Python index and a triple respectively. Nonfinite rotation inputs return
`None`.

The structured operations use matching F32 or F64 inputs. Basic `dot`,
`norm`, `mv` and `matmul` also support half precision. `norm_l1` sums absolute
values and `outer` computes a vector outer product.

- `addmv`, `addr`, `addmm`, `batch_addmv` and `batched_addmm` compute
  `beta * add + alpha * product`. `batch_mv` and `batch_addmv` broadcast
  batch dimensions. The addend must have the exact result shape.
- `matrix_copy` scales and optionally transposes the input. `gram` returns
  `A @ A.T` by default or `A.T @ A` with `transpose=True`.
- `gram_update`, `symmetric_rank1_update`, `symmetric_rank2_update` and
  `symmetric_rank2k_update` read one triangle of the addend and return full
  symmetric matrices. `symmetric_mv` and `symmetric_matmul` also read one
  triangle. The lower triangle is the default.
- `triangular_mv`, `triangular_matmul` and `triangular_solve` support
  `unit_diagonal=True` to ignore the stored diagonal. Matrix multiplication
  and solves select the triangle before transposing and allow `side="right"`.
  `batch_triangular_solve` accepts matrix right-hand sides.
  `batch_triangular_solve_vector` treats the final axis as a vector.

```python
import numpy as np
from rivet import linalg

a = np.array([[2., 0.], [1., 4.]])
b = np.array([[2., 5.], [4., 6.]])
x = linalg.batch_triangular_solve_vector(a, b)
np.testing.assert_allclose(x @ a.T, b)
```

## Proposed Python ownership model for exclusive writes

Python currently exposes immutable tensors and pure functions. The following
design reserves mutation for a separate future handle.

1. Create a private, non-copyable Python owner around a fresh Rust allocation
   or an explicit copy of a Python tensor. Calling Rust
   `Tensor::try_into_exclusive` consumes the allocation atomically. Shared
   handles, live views, read-only buffers and outstanding exports must fail
   this transfer. Preserve the original handle on failure.
2. Store `Option<ExclusiveTensor>` behind a lock. Exclusive operations acquire
   the lock without blocking, validate shapes, dtypes and aliases before
   writing, and keep the guard through work detached from Python. For
   operations such as swap, reject repeated owners and lock in stable order.
   Guard release must survive error paths. Forbid buffer exports, views and
   cloning while exclusive.
3. Publishing takes the value once and calls `ExclusiveTensor::into_tensor`.
   All Python aliases then see the consumed state. Further operations fail
   deterministically. Cover concurrent use, repeated publication, failed
   transfers and outstanding NumPy or DLPack exports before exposing writes.
