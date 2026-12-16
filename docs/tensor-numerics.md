# Tensor probability, special functions and integer math

The [Rust API](../crates/rivet-core/src/tensor/ops/numerics.rs) and
[Python methods](../crates/rivet-python/src/tensor/numerics.rs) use the same
[CPU kernels](../crates/rivet-core/src/backend/native/kernels/elementwise/numerics.rs). Operations
preserve the left operand's dtype and return fresh contiguous storage. They
accept offset, transposed and broadcast views. The floating-point functions
in this guide evaluate in F64 and round the final result to the storage dtype.

## Probabilities

```python
import numpy as np
from rivet import Tensor

logits = Tensor([[1000.0, 1000.0, -1000.0], [2.0, 3.0, 4.0]])
keep = Tensor([[1, 1, 0], [0, 0, 0]], dtype="uint8")
p = logits.masked_softmax(keep, dim=-1)
np.testing.assert_allclose(p.numpy(), [[0.5, 0.5, 0.0], [0, 0, 0]])
assert logits.log_softmax()[0, 2].item() < -2000
```

```rust
use rivet_core::{Device, Tensor};

let logits = Tensor::from_slice(&[1000f32, 1000., -1000., 2., 3., 4.], (2, 3), &Device::Cpu)?;
let keep = Tensor::from_slice(&[1u8, 1, 0, 0, 0, 0], (2, 3), &Device::Cpu)?;
let p = logits.masked_softmax(&keep, 1)?;
assert_eq!(p.to_vec::<f32>()?, [0.5, 0.5, 0., 0., 0., 0.]);
assert!(logits.log_softmax(1)?.get(0)?.get(2)?.to_scalar::<f32>()? < -2000.);
```

Use `softmax(dim)` or `log_softmax(dim)` along a floating tensor's axis.
Python defaults to `dim=-1`. Rust takes a normalized `usize` axis. Scalars
have no axis, and empty tensors preserve their empty shape. The kernel
subtracts the lane maximum before exponentiation. Log probabilities are
computed directly from centered logits, so a tiny probability can retain a
finite log value even when softmax rounds it to zero.

For `masked_softmax(mask, dim)`, nonzero U8 entries participate. The mask
must broadcast to the shape of the logits. Masked entries are zero in the
result and excluded from every reduction, even when they contain NaN.

| Participating values along a lane | Result |
| --- | --- |
| None | All zeros |
| At least one NaN | All participating entries are NaN |
| One or more positive infinities | Equal mass on positive infinities and zero elsewhere |
| All negative infinities | Equal mass across participating entries |
| Finite maximum | Ordinary normalized exponentials, with zero mass on negative infinities |

Log-softmax follows the same unmasked rules and uses negative infinity
for zero mass assigned to nonmaximal entries in infinite lanes.

## Floating-point functions and activations

| Methods | Contract |
| --- | --- |
| `sin`, `cos`, `tan`, `asin`, `acos`, `atan` | Angles in radians. Invalid real inputs produce NaN. |
| `y.atan2(x)`, `x.hypot(y)` | Quadrant-aware angle and scaled Euclidean length. |
| `deg2rad`, `rad2deg` | Elementwise degree and radian conversion. |
| `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh` | Hyperbolic functions and their real inverses. |
| `erf` | Error function via Rust's libm crate. |
| `sigmoid`, `silu` | Evaluate sigmoid separately for each sign to avoid overflow, then multiply by the input for SiLU. |
| `softplus` | Evaluate `max(x, 0) + log1p(exp(-abs(x)))`. |
| `relu`, `leaky_relu(negative_slope)` | ReLU also accepts integer tensors. Python's negative slope defaults to 0.01 for leaky ReLU. |
| `gelu` | The tanh approximation with cubic coefficient 0.044715. |
| `gelu_erf` | Gaussian CDF formula using `0.5 * x * erfc(-x / sqrt(2))`, preserving the small negative tail. |

SiLU and both GELU variants return negative zero at negative infinity.
NaNs propagate through every activation.

## Division, powers and bitwise operations

Pairwise methods broadcast tensor operands. Except for `powi`, they require
matching dtypes. Rust supplies `*_scalar` methods for typed right operands.
Python also accepts a scalar directly, with the scalar converted to the
left dtype. This applies to `atan2` and `hypot` as well.

```python
from rivet import Tensor

x = Tensor([-7, 7], dtype="int64")
assert (x % 3).numpy().tolist() == [2, 1]
assert x.fmod(3).numpy().tolist() == [-1, 1]
assert (x // 3).numpy().tolist() == [-3, 2]
assert (x >> 1).numpy().tolist() == [-4, 3]
assert Tensor([2.0, 4.0]).powi(Tensor([-1, -2])).numpy().tolist() == [0.5, 0.0625]
```

- `floor_divide` (`//`) rounds toward negative infinity. `remainder` (`%`)
  has the divisor's sign, while `fmod` has the dividend's sign. Integer
  division by zero raises `ZeroDivisionError` in Python. A signed minimum
  divided by −1 wraps to that minimum and yields a zero remainder. Floating
  division by zero follows IEEE division, with NaN for the two remainder
  operations.
- `powi` accepts a broadcastable integer exponent tensor of any integer
  dtype. Floating bases accept signed 32-bit exponent values, including
  −2³¹. Integer bases require nonnegative exponents, with products wrapping
  in the base dtype. The zeroth power is one, including for zero.
  Python `x.powi(n)` accepts a signed scalar through an I64 scalar tensor.
  Rust can pass `&Tensor::full(n, (), x.device())?` to `powi`. The existing
  `powi_scalar(u32)` uses repeated multiplication in the storage dtype.
- `bitwise_and` (`&`), `bitwise_or` (`|`), `bitwise_xor` (`^`),
  `bitwise_not` (`~`), `bitwise_left_shift` (`<<`) and
  `bitwise_right_shift` (`>>`) preserve integer bit patterns. Shift counts
  must be in `[0, element_bits)`. Signed right shifts extend the sign bit.
  A U8 bitwise complement inverts all eight bits. Use
  [logical_not](tensor-masks.md) for a 0/1 mask.

See the [Rust tests](../crates/rivet-core/tests/tensor_numerics.rs) and
[Python comparisons](../tests/test_tensor_numerics.py).
