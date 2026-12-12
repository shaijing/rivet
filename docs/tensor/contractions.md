# Tensor contractions and feature normalization

These operations accept CPU tensors of the same floating dtype (F16, BF16,
F32 or F64). Results retain that dtype.

## Contracting axes

Rust `a.tensordot(&b, &[-1, 0], &[0, 1])` pairs the last axis of `a`
with the first axis of `b`, then the first axis of `a` with the second
axis of `b`. Sizes within a pair must agree. Each axis may appear once
per operand. Output axes follow the free axes of `a`, then those of `b`.
An empty list on both sides computes an outer product.

Rust `a.tensordot_axes(&b, k)` pairs the last `k` axes of `a` with the
first `k` axes of `b`. Python accepts either form through `axes`, with
a default count of two.

`Tensor::einsum(equation, &[&a, &b])` accepts ASCII letters for axes.
An ellipsis covers zero or more axes and aligns them from the right.
Shared labels broadcast across operands. Repeating a label within a single
operand requires equal axis sizes and selects a diagonal. An explicit
output can reorder or sum over axes, including the ellipsis. Implicit
output places the ellipsis first and sorts labels occurring exactly once
by ASCII code. Empty input terms represent scalars.

```python
from rivet import Tensor

x = Tensor([[1., 2.], [3., 4.]], dtype="float32")
product = x.tensordot(x, axes=1)
assert product.numpy().tolist() == [[7., 10.], [15., 22.]]
assert Tensor.einsum("...ij,...jk->...ik", [x, x]).numpy().tolist() == product.numpy().tolist()
assert Tensor.einsum("ii", [x]).numpy().item() == 5.
```

Permutations and diagonal selections retain shared storage. Contractions
execute left to right, reducing labels when their last use is reached.
The implementation uses matrix multiplication for shared reduction axes
and broadcast multiplication for outer or elementwise products. Grouping
strided axes for matrix multiplication may require a copy. Contracting
over an empty axis contributes zero.

## Feature normalization

`layer_norm` subtracts each group's mean and divides by
`sqrt(population_variance + eps)`. `rms_norm` divides the original values
by `sqrt(mean(x²) + eps)`. Both use scaled F64 statistics and apply optional
weight before casting back to the input dtype. Layer normalization accepts
an additional bias after weighting.

The normalized shape must match one or more trailing nonempty dimensions.
Weight and bias must broadcast to that shape. Groups may be batched across
any number of leading dimensions, including empty batches. Epsilon must be
finite and positive. Python defaults to the final axis and `eps=1e-5`.
Image channel normalization in vision transforms takes externally supplied
channel statistics. These tensor methods compute statistics from the input.

```rust
use rivet_core::{Device, Tensor};

let x = Tensor::from_slice(&[1f32, 3., 2., 4.], [2, 2], &Device::Cpu)?;
let y = x.layer_norm(&[2], None, None, 3.)?;
assert_eq!(y.to_vec::<f32>()?, [-0.5, 0.5, -0.5, 0.5]);
let rms = x.rms_norm(&[2, 2], None, 1e-5)?;
assert_eq!(rms.dims(), x.dims());
```
