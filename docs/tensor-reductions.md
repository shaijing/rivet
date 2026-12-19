# Tensor reductions and cumulative operations

## Axes and output shapes

Python accepts one integer or a sequence of integers in `dim`. The existing
`log_sum_exp` keyword is `dims`. Omit the argument or use `None` to reduce
all axes. Negative axes count from the end. A duplicate axis after
normalization raises `ValueError`, except that `log_sum_exp` retains its
existing behavior of reducing each distinct axis once.

```python
import numpy as np
from rivet import Tensor

x = Tensor.from_numpy(np.arange(24, dtype=np.float32).reshape(2, 3, 4))
assert x.min().shape == ()
assert x.sum([]).same_storage(x)
assert x.mean((0, -1), keepdim=True).shape == (1, 3, 1)
assert x.log_sum_exp(dims=[2, -1], keepdim=True).shape == (2, 3, 1)
np.testing.assert_array_equal(x.max((0, 2)).numpy(), [15, 19, 23])
```

Rust keeps the single-axis `usize` APIs. The new `*_dims` methods use
`&[isize]` for signed axes and take a `keepdim` flag. Pass every axis
explicitly for a full reduction, or use a dedicated method such as
`sum_all()` or `prod_all()`.

```rust
use rivet_core::{Device, Tensor};

let x = Tensor::arange(0i32, 24, &Device::Cpu)?.reshape((2, 3, 4))?;
assert_eq!(x.max_dims(&[0, -1], false)?.to_vec::<i32>()?, [15, 19, 23]);
assert_eq!(x.mean_dims(&[0, -1], true)?.dims(), &[1, 3, 1]);
assert_eq!(x.prod(2)?.dims(), &[2, 3]);
let (std, mean) = x.std_mean_dims(&[0, -1], false, 0)?;
assert_eq!(std.dims(), mean.dims());
```

For `sum`, `mean`, `prod`, `min`, `max` and `log_sum_exp`, an explicit
empty list keeps the original tensor and layout. With `keepdim=True`,
each reduced axis remains in the output with length one. Otherwise
reduced axes disappear. Multi-axis reductions traverse each group in
logical row-major order, independent of the supplied axis order.
Log-sum-exp retains descending axis order and rounds to the input dtype
after each axis.

## Numeric behavior

| Operation | Accumulation and output |
| --- | --- |
| `sum`, `prod` | Accumulate in the input dtype. Integer overflow wraps. The empty identities are zero and one respectively. |
| `min`, `max` | Preserve dtype and propagate NaNs. An empty group raises an error. |
| `mean` | Return the input dtype. Multi-axis integer means use an exact I128 sum with a single division truncating toward zero. Floating-point means accumulate in F64. An empty group raises an error. |
| `log_sum_exp` | Floating-point inputs only. The maximum is subtracted before exponentiation. NaN propagates. An all-negative-infinity group returns negative infinity. |
| `var`, `std`, `var_mean`, `std_mean` | Use the denominator `group_size - correction`. Results preserve the input dtype. Integer outputs truncate toward zero and saturate at the dtype limits. |

The default `correction=1` computes sample variance or standard deviation.
Use `correction=0` for population statistics. A group must have more
observations than the correction. With no selected axes, each element is
its own group. For finite inputs this produces zero variance with
`correction=0` and an error with the default correction.

```python
from rivet import Tensor

x = Tensor([[1., 2., 3.], [4., 5., 6.]])
std, mean = x.std_mean(-1, keepdim=True)
assert std.numpy().tolist() == [[1.0], [1.0]]
assert mean.numpy().tolist() == [[2.0], [5.0]]
population = x.var(-1, correction=0)
```

Joint operations return the statistic first, followed by its mean.
Eager and JIT use the same StableHLO decomposition. It computes the mean
offset and the sum of squared deviations in F64. Floating-point groups
use the first observation as an anchor, with a prescaled mean as a
fallback when subtraction or summation overflows. Integer groups use
their exact truncated mean as the anchor. Subtraction for same-sign
integers happens before conversion so adjacent I64 values remain
distinguishable. Standard deviation takes the square root before casting
to the output dtype. NaNs and infinities produce NaN dispersion, while
the mean follows the input signs.

## Cumulative operations

`cumsum(dim)`, `cumprod(dim)`, `cummin(dim)` and `cummax(dim)` preserve
the input shape. The sum and product use input-dtype arithmetic, including
wrapping integer operations. The extrema return a pair of tensors containing
the values and their zero-based I64 positions along the axis. The earliest
equal value wins. The first NaN and its position persist for the rest of
that lane. An empty axis yields empty results. For compatibility,
`cumsum(0)` and `cumsum(-1)` on a Python scalar return the same view.

```python
from rivet import Tensor

values, indices = Tensor([3, 1, 1, 2]).cummin(-1)
assert values.numpy().tolist() == [3, 1, 1, 1]
assert indices.numpy().tolist() == [0, 1, 1, 1]
```

See the [Rust tests](../crates/rivet-core/tests/tensor_reductions.rs) and
[NumPy comparisons](../tests/test_tensor_reductions.py).
