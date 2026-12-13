# Tensor masks, label encoding and numeric checks

The same Rust kernels serve the Python methods. Masks have dtype `uint8`.
Zero means false and any other byte means true. Logical and comparison
operations return canonical 0/1 bytes.

## Filter and replace values

```python
import numpy as np
from rivet import Tensor

x = Tensor([[1.0, np.nan], [np.inf, -2.0]], dtype="float32")
finite = x.is_finite()
assert x.contains_nan()
assert x.mask_select(finite).numpy().tolist() == [1.0, -2.0]
assert finite.argwhere().numpy().tolist() == [[0, 0], [1, 1]]
rows, cols = finite.nonzero()
assert rows.numpy().tolist() == cols.numpy().tolist() == [0, 1]
assert x.nan_to_num(posinf=5.0).numpy().tolist() == [[1.0, 0.0], [5.0, -2.0]]
```

| Rust | Python | Behavior |
| --- | --- | --- |
| `x.is_nan()?`, `x.is_inf()?`, `x.is_finite()?` | Same method names | Same-shape U8 masks. Integers are always finite. |
| `x.contains_nan()?` | `x.contains_nan()` | Returns a boolean and stops on the first NaN. |
| `x.nan_to_num(0., None, None)?` | `x.nan_to_num()` | One pass replaces NaNs with zero and infinities with the signed finite extrema of the input dtype. Integer input shares storage. |
| `m.logical_not()?` | `m.logical_not()` | Invert a U8 mask. |
| `m.logical_and(&n)?`, `logical_or`, `logical_xor` | `m.logical_and(n)`, `logical_or`, `logical_xor` | Pairwise logic with trailing-axis broadcasting. |
| `m.any()?`, `m.all()?` | `m.any()`, `m.all()` | Return scalar U8 tensors. Empty OR is false, empty AND is true. |
| `m.any_dim(1, true)?`, `m.all_dim(1, true)?` | `m.any(1, keepdim=True)`, `m.all(1, keepdim=True)` | Reduce a single axis. Python accepts negative axes. |
| `x.mask_select(&m)?` | `x.mask_select(m)` | Broadcast both operands and compact selected values into independent 1D storage in logical row-major order. |
| `x.argwhere()?` | `x.argwhere()` | Return I64 coordinates of nonzero elements with shape `[hits, rank]`. A scalar produces `[1, 0]` or `[0, 0]`. |
| `x.nonzero()?` | `x.nonzero()` | Return one index vector per axis as a Rust vector or Python tuple. These views share the coordinate allocation. A scalar returns zero vectors. |

Both coordinate methods accept every numeric dtype. Positive and negative zero
are zero, while NaNs and infinities are nonzero. Use `is_finite` to exclude them.
The optional `nan`, `posinf` and `neginf` replacements are converted to the
source dtype. Finite values, including negative zero, keep their representation.

## Encode labels

```rust
use rivet_core::{Device, DType, Tensor};

let ids = Tensor::from_slice(&[2i64, -1, 0], 3, &Device::Cpu)?;
let channels = ids.one_hot_as(3, 0, DType::U8, Some(-1))?;
assert_eq!(channels.to_vec::<u8>()?, [0, 0, 1, 0, 0, 0, 1, 0, 0]);
let custom = ids.one_hot_fill(3, -1, 5i64, -2i64, Some(-1))?;
assert_eq!(custom.get(1)?.to_vec::<i64>()?, [-2, -2, -2]);
```

```python
from rivet import Tensor

ids = Tensor([2, -1, 0], dtype="int64")
channels = ids.one_hot(3, dim=0, dtype="uint8", ignore_index=-1)
assert channels.numpy().tolist() == [[0, 0, 1], [0, 0, 0], [1, 0, 0]]
custom = ids.one_hot_fill(3, 5, -2, dtype="int64", ignore_index=-1)
assert custom[1].numpy().tolist() == [-2, -2, -2]
```

Both `ids.one_hot(3)` forms append a float32 axis using 1 and 0 by default.
Rust uses `one_hot_as` for the explicit dtype and axis and infers the dtype
of `one_hot_fill` from the two fills. Python accepts `dtype` on both.
The class count must be positive. An ignored label leaves every slot at the
off value. Other labels must be integers in `[0, num_classes)`. The axis is
relative to the output rank. Empty inputs keep all empty axes.

## Compare with a reference

Rust accepts `a.is_close(&b, rtol, atol, equal_nan)?` for an elementwise mask
and `a.all_close(&b, rtol, atol, equal_nan)?` for an early-exit boolean.
Python defaults to `rtol=1e-5`, `atol=1e-8`, `equal_nan=False`.
Both inputs must have the same dtype and broadcastable shapes. Tolerances
must be finite and nonnegative. The finite comparison uses
`abs(a-b) <= atol + rtol * abs(b)`. Integer differences are computed exactly
before comparing to the floating-point threshold. Same-sign infinities compare
equal. NaNs only compare equal to other NaNs when explicitly enabled.
An empty comparison is vacuously true for `all_close`.

## Compaction tradeoffs

`cargo bench -j 12 -p rivet-core-bench --bench mask_select -- --noplot` compares
the exact-size implementation against a growing Rust vector copied into
aligned tensor storage. The benchmark checks equal logical results and
records Rust allocations in a separate warmed call. Each input is F32
`[256, 256]` with a U8 mask of the same shape. Both inputs have element
strides `[256, 1]` for dense cases and `[1, 256]` for transposed cases.

| Layout | Selected | Exact µs | Growing µs | Allocations exact / growing | Result bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 100% | 3.90 | 35.83 | 5 / 20 | 262,144 |
| Dense | 50% | 11.86 | 19.00 | 5 / 19 | 131,072 |
| Dense | 1/32 | 13.88 | 13.48 | 5 / 15 | 8,192 |
| Transposed | 100% | 87.40 | 218.34 | 7 / 22 | 262,144 |
| Transposed | 50% | 64.05 | 192.72 | 8 / 21 | 131,072 |
| Transposed | 1/32 | 53.80 | 163.02 | 8 / 17 | 8,192 |

These local Criterion estimates illustrate a small sparse-dense tradeoff.
Counting first avoids temporary payload storage across all six cases.
The result byte counts exclude the growing vector's intermediate copies.
