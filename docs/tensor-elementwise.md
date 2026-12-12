# Signed axes and elementwise math

## Choosing an axis

Rivet resolves ordinary negative axes against the input rank. For a rank-three
tensor, `-3` means the first axis and `-1` means the last. Insertion axes for
`unsqueeze`, `stack` and `one_hot` use the output rank, so `-1` appends a new
axis. A scalar has no ordinary axes and has one insertion position.

The Rust helpers `normalize_axis`, `normalize_insert_axis` and
`normalize_axes` return indices usable with existing `usize` methods.
Python exposes the same helpers and resolves signed axis arguments in the
bindings through Rust. Normalization preserves order and rejects duplicate
axes, including aliases such as `[0, -2]` on a matrix. The existing
`log_sum_exp` operation coalesces duplicates. See [reductions](tensor-reductions.md)
for empty lists, omitted axes and scalar cumulative sums.

```rust
use rivet_core::{Device, Tensor};

let x = Tensor::arange(0f32, 6., &Device::Cpu)?.reshape((2, 3))?;
let axis = x.normalize_axis(-1)?;
assert_eq!(x.sum(axis)?.to_vec::<f32>()?, [3., 12.]);
assert_eq!(x.normalize_axes(&[-1, 0])?, [1, 0]);
let row = Tensor::from_slice(&[1f32, 2., 3.], 3, &Device::Cpu)?;
let limited = x.broadcast_minimum(&row)?;
assert_eq!(limited.to_vec::<f32>()?, [0., 1., 2., 1., 2., 3.]);
assert!(x.log1p()?.expm1()?.all_close(&x, 1e-5, 1e-7, false)?);
```

## Elementwise operations

```python
from rivet import Tensor

x = Tensor.arange(6, dtype="float32").reshape((2, 3))
assert x.normalize_axes([-1, 0]) == [1, 0]
assert x.sum(-1).numpy().tolist() == [3.0, 12.0]
row = Tensor([1, 2, 3], dtype="float32")
assert x.minimum(row).numpy().tolist() == [[0, 1, 2], [1, 2, 3]]
assert x.log1p().expm1().all_close(x)
assert Tensor([15, 25, -15]).round_to(-1).numpy().tolist() == [20, 20, -20]
```

| Methods | Inputs | Behavior |
| --- | --- | --- |
| `minimum`, `maximum` | Same dtype | Rust requires the same shape. Python broadcasts by default and accepts `broadcast=False` for strict shapes. |
| `broadcast_minimum`, `broadcast_maximum` | Same dtype | Both APIs broadcast trailing dimensions. |
| `minimum_scalar`, `maximum_scalar` | Typed scalar | Python also accepts a scalar directly in `minimum` or `maximum`. |
| `clamp_min`, `clamp_max`, `clamp` | Typed bounds | Apply the lower bound first and the upper bound second. Reversed finite bounds yield the upper bound. |
| `exp`, `log`, `expm1`, `log1p` | Floating point | Natural exponential and logarithm. The latter two preserve small differences near zero. |
| `sqrt`, `recip`, `rsqrt` | Floating point | Square root, reciprocal and reciprocal of the square root. Zero and negative inputs follow IEEE floating-point semantics. |
| `square` | All numeric types | Multiply in the input dtype, with wrapping integer multiplication. |
| `floor`, `ceil`, `trunc` | All numeric types | Round toward negative infinity, positive infinity or zero. Integer values are unchanged. |
| `sign` | All numeric types | Return −1, 0 or 1 in the input dtype. Signed zeros and NaNs are preserved. |
| `round`, `round_to` | All numeric types | Round ties to even. Python also accepts `round(x, ndigits)`. The result remains a tensor. |

Pairwise extrema prefer a numeric value when the other operand is NaN,
and return NaN for two NaNs. For mixed signed zeros the minimum is −0 and the
maximum is +0. Axis-wise `min` and `max` propagate NaNs.

The unary floating kernels evaluate F16 and BF16 in F32 and round once on
store. F32 and F64 use their native precision. `round_to(d)` scales by
`10 ** abs(d)`. Negative places select tens, hundreds and larger units.
Binary floating-point scaling can shift decimal ties. Magnitudes above 38
decimal places for F16, BF16 and F32, or 308 for F64, raise an error.
The integer path uses I128 quotient and remainder, so it preserves large
I64 values. An unrepresentable rounded integer raises `OverflowError` in Python.
