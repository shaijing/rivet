# Tensor operations in Rust and Python

The Python methods on `rivet.Tensor` call the corresponding `rivet_core::Tensor` methods. The [PyO3 bindings](../crates/rivet-python/src/tensor.rs) handle argument conversion. Type checkers see [the Tensor declarations](../src/rivet/_tensor.pyi) through the `TYPE_CHECKING` import in [rivet](../src/rivet/__init__.py).

## Tensor guides

- [First-order autograd and recording modes (中文)](autograd-recording.md)
- [Multi-input gradients](autograd-multi.md), [broadcast arithmetic](autograd-arithmetic.md), [reductions and views](autograd-shape.md)
- [Matrix products and linear regression training](autograd-training.md)
- [Indexing](autograd-indexing.md), [activations](autograd-activation.md) and [feature normalization](autograd-normalization.md)
- [Elementary functions, probability and tensor composition](autograd-math.md)
- [Auxiliary outputs](autograd-aux.md) and [operator support matrix](autograd-support.md)
- [Construction, arithmetic and indexed updates](tensor-basic.md)
- [Signed axes, extrema and elementary functions](tensor-elementwise.md)
- [Numeric checks, mask selection and label encoding](tensor-masks.md)
- [Multi-axis reductions, statistics and cumulative operations](tensor-reductions.md)
- [Slicing and storage ownership](tensor-views.md)
- [Linear algebra and vector statistics](tensor-linear.md)
- [Tensor contraction and feature normalization](tensor-contractions.md)
- [Pooling, resampling, convolution and folding](tensor-spatial.md)
- [Fourier transforms and short-time spectra](tensor-spectral.md)
- [Quantized caches, NPY, NPZ and SafeTensors](tensor-optional.md)
- [Padding and backend capabilities](tensor-backends.md)

- [Sorting, Top-K and quantiles](tensor-ordering.md)
- [Advanced indexing and functional updates](tensor-advanced.md)
- [Grids, padded sequences and counts](tensor-data.md)
- [Reproducible streams and weighted sampling](tensor-sampling.md)
- [Probabilities, special functions and integer math](tensor-numerics.md)

- [Second derivatives](autograd-higher.md) and [low-precision inputs](autograd-precision.md)
- [Convolution and pooling gradients](autograd-spatial.md) and [spectral adjoints](autograd-spectral.md)

## Design proposals

- [Autograd extension assessment](autograd-extensions.md)

- [Automatic differentiation in Rust and Python (中文设计草案)](tensor-autograd.md)

## Operation examples

These examples use a two-row matrix. The second row contains the values 4, 2 and 0.

```rust
use rivet_core::{Device, Tensor};
let x = Tensor::from_slice(&[3i32, 1, 1, 4, 2, 0], [2, 3], &Device::Cpu)?;
let column = x.get_on_dim(1, 1)?;
let row = x.get(0)?;
let scores = x.to_dtype(rivet_core::DType::F32)?;
assert_eq!(column.to_vec::<i32>()?, [1, 2]);
assert_eq!(row.to_vec::<i32>()?, [3, 1, 1]);
assert_eq!(scores.log_sum_exp(&[1])?.dims(), &[2]);
```

```python
from rivet import Tensor

x = Tensor([[3, 1, 1], [4, 2, 0]], dtype="int32")
column = x.get_on_dim(1, 1)
row = x[0]
scores = x.astype("float32")
```

| Rust | Python | Result |
| --- | --- | --- |
| `x.get_on_dim(1, 1)?` | `x.get_on_dim(1, 1)` | A view of the second column, `[1, 2]`. The indexed axis is removed. |
| `x.unfold(1, 2, 1)?` | `x.unfold(1, 2, 1)` | A view of shape `(2, 2, 2)`. The first row yields overlapping windows `[[3, 1], [1, 1]]`. |
| `Tensor::stack_padded(&[&column, &row], &[3], -1i32)?` | `Tensor.stack_padded([column, row], (3,), fill=-1)` | A new contiguous tensor containing `[[1, 2, -1], [3, 1, 1]]`. |
| `x.roll(-1, 1)?` | `x.roll(-1, 1)` | One position left on axis 1, yielding `[[1, 1, 3], [2, 0, 4]]`. |
| `scores.log_sum_exp(&[1])?` | `scores.log_sum_exp([1])` | One log-sum-exp value per row, approximately `[3.239545, 4.142932]`. |
| `x.argsort_last_dim(false)?` | `x.argsort_last_dim()` | Ascending int64 indices `[[1, 2, 0], [2, 1, 0]]`. Set `descending=True` in Python or pass `true` in Rust for descending order. |

## Choosing an operation

- `x[:, 1]` also selects the second column. `get_on_dim` accepts a nonnegative axis and index, which is useful when the axis is determined at runtime. `index_select` accepts a vector of indices and retains that axis.
- `unfold(dim, size, step)` appends the window axis. The step must be positive. A zero-sized window yields `dim_size // step + 1` empty windows. Overlapping windows can refer to the same element.
- `stack` requires equal input shapes. `stack_padded` accepts different sizes within the requested sample shape and fills the end of each axis. All tensors must have the same rank and dtype. Python converts the fill value to that dtype, preserving integer precision and rejecting out-of-range integers.
- `roll` takes a signed 32-bit shift. Empty tensors and whole rotations reuse the original storage. Other shifts allocate a new result.
- `log_sum_exp` reduces floating-point tensors over each distinct axis once. An empty axis list returns the original view. Reducing a zero-length axis raises an error.
- `argsort_last_dim` and its Rust alias `arg_sort_last_dim` return the permutation for every row. `argmin` and `argmax` each return a single index per reduction. Sorting keeps equal values in input order and places NaNs last in both directions. A scalar has no sortable dimension.

See [Rust tests](../crates/rivet-core/tests/tensor_parity.rs) and [Python tests](../tests/test_tensor_parity.py) for matching values, stride cases and errors.
