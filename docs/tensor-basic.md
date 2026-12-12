# Tensor construction, arithmetic and indexing

## Construct tensors and read scalars

```python
from rivet import Tensor

x = Tensor.arange(6, dtype="float32").reshape((2, 3))
assert Tensor.arange(5, 0, -2).numpy().tolist() == [5, 3, 1]
assert Tensor.full((), 2**53 + 1).item() == 2**53 + 1
assert x[1, 2].item() == 5.0
assert x.ones_like().dtype == x.zeros_like().dtype == "float32"
```

```rust
use rivet_core::{Device, Tensor};

let x = Tensor::arange(0f32, 6., &Device::Cpu)?.reshape((2, 3))?;
let descending = Tensor::arange_step(5i64, 0, -2, &Device::Cpu)?;
assert_eq!(descending.to_vec::<i64>()?, [5, 3, 1]);
let n = Tensor::full((1i64 << 53) + 1, (), &Device::Cpu)?;
assert_eq!(n.to_scalar::<i64>()?, (1i64 << 53) + 1);
assert_eq!(x.get(1)?.get(2)?.to_scalar::<f32>()?, 5.);
```

Python `full(shape, value)` and `arange(start, end, step)` default to int64
when all numeric arguments are integers, and float32 otherwise. To choose a
different type, pass `dtype=` explicitly. With one argument `arange(end)`
starts at zero. Ranges exclude the end and reject zero steps, nonfinite
arguments and steps that overflow or stop making progress in the chosen
dtype. Floating-point progression uses repeated addition. Integer ranges
compute the length before allocating and write to the final aligned buffer.

`item()` and `bool(x)` accept rank-zero tensors only. For example,
`Tensor([1]).item()` raises `ValueError` while `Tensor([1])[0].item()` returns
1. Numeric zero is false. Use an explicit reduction for a mask. Tensor
comparisons are elementwise, so Python tensors are unhashable. Scalar
arguments must be representable by the input dtype. Comparing an integer
tensor with a Python float raises `TypeError`. Convert one side explicitly
when mixed numeric input is intentional.

When NumPy has no bfloat16 provider, constructing a BF16 tensor from a list
uses a float32 import followed by the Rust BF16 cast. To inspect it in that
environment, use `x.astype("float32").numpy()`.

## Views and copies

| Rust | Python | Behavior |
| --- | --- | --- |
| `squeeze_all()`, `squeeze(dim)` | `squeeze()`, `squeeze(dim)` | Remove all singleton axes or the specified singleton axis. Non-singleton axes remain. |
| `unsqueeze(dim)` | `unsqueeze(dim)` | Insert a singleton axis. Python accepts `-1` to append. |
| `t()` | `t()` | Swap the last two axes of a rank-two or higher tensor. |
| `flatten(start, end)`, `flatten_from(start)`, `flatten_to(end)`, `flatten_all()` | `flatten(start_dim=None, end_dim=None)`, `flatten_all()` | Merge the inclusive range. The default merges all axes. Compatible strides share storage. |
| `chunk(chunks, dim)` | `chunk(chunks, dim=0)` | Return at most the requested number of balanced views. A zero-length axis gives an empty list. |
| `repeat(repeats)` | `repeat(repeats)` | Tile whole axes. A longer shape prepends singleton axes. Shorter repeat lists apply from axis zero. |
| `flip(dims)` | `flip(dims)` | Reverse the selected axes into new contiguous storage. |

Squeezing, inserting, transposing and chunking preserve storage. Repeating
a nonempty axis more than once allocates a result. A repetition with an
empty result can share storage. See [view and slicing rules](tensor-views.md).

## Scalar arithmetic and masks

```python
from rivet import Tensor

x = Tensor([-2, 0, 3], dtype="int32")
assert (10 - x).numpy().tolist() == [12, 10, 7]
assert (x ** 2).numpy().tolist() == [4, 0, 9]
mask = x > 0
assert mask.dtype == "uint8"
assert mask.where_cond(x, x.zeros_like()).numpy().tolist() == [0, 0, 3]
assert x.mask_fill(mask, -1).numpy().tolist() == [-2, 0, -1]
```

| Methods in Rust and Python | Python operators | Contract |
| --- | --- | --- |
| `neg`, `abs` | `-x`, `abs(x)` | Preserve dtype. Signed integer absolute values wrap at the minimum value. |
| `add_scalar`, `sub_scalar`, `mul_scalar`, `div_scalar`, `rsub_scalar`, `rdiv_scalar` | `+`, `-`, `*`, `/` in either order | Convert the scalar to the tensor dtype. Two tensor operands broadcast and must share a dtype. |
| `affine(mul, add)`, `clamp(min, max)`, `elu(alpha)` | Method calls | Affine takes f64 coefficients. Clamp takes typed bounds. ELU uses floating inputs. |
| `powf(exponent)`, `powi_scalar(exponent)`, `pow(rhs)`, `broadcast_pow(rhs)` | `x ** exponent` | Scalar exponents use `powf` on float tensors or a nonnegative u32 exponent on integers. Float tensor exponents broadcast with `**`. Explicit `pow` requires equal shapes. |
| `eq/ne/lt/le/gt/ge`, corresponding `*_scalar` | `== != < <= > >=` | Return a U8 mask. Rust has separate scalar methods. Python named comparisons accept tensors or scalars. |
| `where_cond(on_true, on_false)` | Method call on the mask | All three inputs broadcast to a common shape. Nonzero U8 bytes select `on_true`. |

Integer arithmetic wraps at dtype boundaries. Integer division truncates
toward zero and raises `ZeroDivisionError` in Python on a zero denominator.
Floating operations preserve IEEE infinities and NaNs. Integer powers use
repeated squaring with the tensor dtype. Modular powers are unsupported.

## Indexed reads and updates

These methods keep the Rust argument order in Python. Dimension numbers in
Python can be negative. Integer index tensors require nonnegative in-range
entries and may be strided. Updates return a new tensor and leave all inputs
unchanged, including aliased views.

| Method | Result |
| --- | --- |
| `gather(indexes, dim)` | One input value per index, with the shape of the index tensor. |
| `embedding(indexes)` | Select rows of a matrix with a one-dimensional index tensor. |
| `scatter(indexes, source, dim)` | Replace indexed values. The last write in logical row-major order wins. |
| `scatter_add(indexes, source, dim)` | Accumulate all contributions, including repeated indices. |
| `index_add(indexes, source, dim)` | Add whole slices addressed by a one-dimensional index tensor. |
| `slice_scatter(source, dim, start)` | Replace a contiguous interval along one dimension, preserving the other dimensions. |

## Vector operations

`dot(rhs)` takes equal-length float vectors. `norm()` returns the L2 norm
over all elements. Both return rank-zero tensors, including zero for empty
inputs. The CPU F64 fallback scales the sum of squares for extreme values.
`norm_l1()` sums absolute values and `outer(rhs)` computes a vector outer
product on F32 or F64. `mv(rhs)` multiplies a rank-two matrix by a vector.
Use `rivet.linalg` for mixed NumPy and Tensor matrix inputs.

```python
from rivet import Tensor

v = Tensor([3, 4], dtype="float64")
assert v.dot(v).item() == 25
assert v.norm().item() == 5
assert v.norm_l1().item() == 7
assert v.outer(v).mv(v).numpy().tolist() == [75, 100]
```
