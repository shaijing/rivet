# Tensor creation, sequence batches and category counts

## Create a grid

```python
from rivet import Tensor

x = Tensor.linspace(-1, 1, 3)
y = Tensor.arange(2, dtype="float32")
xx, yy = Tensor.meshgrid([x, y], indexing="xy")
assert xx.shape == yy.shape == (2, 3)
assert xx.same_storage(x) and yy.same_storage(y)
points = Tensor.cartesian_grid([x, y], indexing="xy")
assert points.shape == (2, 3, 2)
assert points[1, 2].numpy().tolist() == [1., 1.]
```

```rust
use rivet_core::{DType, Device, GridIndexing, Tensor};

let d = &Device::Cpu;
let x = Tensor::linspace(-1f32, 1., 3, true, d)?;
let y = Tensor::arange(0f32, 2., d)?;
let views = Tensor::meshgrid(&[&x, &y], GridIndexing::XY)?;
assert!(views[0].same_storage(&x));
let points = Tensor::cartesian_grid(&[&x, &y], GridIndexing::XY)?;
assert_eq!(points.dims(), &[2, 3, 2]);
let eye = Tensor::eye(2, 3, 1, DType::I64, d)?;
assert_eq!(eye.to_vec::<i64>()?, [0, 1, 0, 0, 0, 1]);
let powers = Tensor::logspace(0., 2., 3, 2., true, DType::F32, d)?;
assert_eq!(powers.to_vec::<f32>()?, [1., 2., 4.]);
```

| Python call | Contract shared with Rust |
| --- | --- |
| `x.full_like(value)` | Allocate a contiguous result with the shape, dtype and device of x. Rust requires a matching typed fill. |
| `Tensor.eye(rows, cols=None, diagonal=0, dtype="float32")` | The default is square. A positive diagonal moves right. A diagonal outside the rectangle yields all zeros. Rust takes an explicit column count. |
| `Tensor.linspace(start, end, steps, endpoint=True, dtype="float32")` | Zero steps give an empty vector and one step gives the start. With integer endpoints and an integer dtype, interpolate exactly in I128 and truncate toward zero. Rust infers the output dtype from its typed endpoints. |
| `Tensor.logspace(start, end, steps, base=10., endpoint=True, dtype="float32")` | Exponents follow the same spacing. The base must be finite and positive. Results use a floating dtype. |
| `Tensor.meshgrid(vectors, indexing="ij")` | Each rank-one input becomes a view with zero strides along the other axes. IJ keeps axis order and XY swaps the first two axes. The list must be nonempty. |
| `Tensor.cartesian_grid(vectors, indexing="ij")` | Stack coordinates in input order along a new final axis. All vectors must have the same dtype. |

## Pad and reduce sequences

```python
from rivet import Tensor

samples = [Tensor([0., 4.]), Tensor([2.]), Tensor.zeros((0,), dtype="float64")]
batch, lengths = Tensor.pad_sequence(
    samples, padding_value=float("nan"), padding_side="left", return_lengths=True
)
mask = lengths.lengths_to_mask(padding_side="left")
assert lengths.numpy().tolist() == [2, 1, 0]
assert mask.numpy().tolist() == [[1, 1], [0, 1], [0, 0]]
assert batch.masked_mean(mask, -1).numpy().tolist() == [2., 2., 0.]
assert batch.masked_sum(mask, -1).numpy().tolist() == [4., 2., 0.]
```

```rust
use rivet_core::{Device, PaddingSide, Tensor};

let x = Tensor::from_slice(&[0f32, 4.], 2, &Device::Cpu)?;
let y = Tensor::full(2f32, 1, &Device::Cpu)?;
let (batch, lengths) = Tensor::pad_sequence(&[&x, &y], f32::NAN, PaddingSide::Left)?;
let mask = lengths.lengths_to_mask(None, PaddingSide::Left)?;
let means = batch.masked_mean(&mask, Some(&[-1]), false)?;
assert_eq!(means.to_vec::<f32>()?, [2., 2.]);
```

Each sample has shape `[length, ...]` and all trailing dimensions, dtypes and
devices must match. The batch has shape `[batch, longest, ...]`. The Rust
method always returns the batch and I64 lengths. Python returns the batch by
default. The default fill is zero and the default side is right.

`lengths_to_mask(max_len=None, padding_side="right")` accepts a vector of
nonnegative integers and returns U8 validity flags. The default width is the
maximum length, or zero for an empty vector. A shorter explicit width is an
error. For a batch of feature vectors, use `mask.unsqueeze(-1)` so the mask
broadcasts over the feature dimension.

The data and mask broadcast before axis resolution. Omit `dim` for a global
reduction, or pass a signed axis or sequence. An empty list preserves every
axis and replaces excluded values with zero. Masked values, including NaN,
are skipped. Fully masked groups and empty groups return zero. Sums follow
the input dtype. Means accumulate in F64 or I128 and return the input dtype,
with integer division truncating toward zero.

## Choose a counting operation

```python
from rivet import Tensor

labels = Tensor([2, 0, 2, 4])
assert labels.bincount().numpy().tolist() == [1, 0, 2, 0, 1]
values, counts = Tensor([-3, 2**54, -3]).unique_with_counts()
assert values.numpy().tolist() == [-3, 2**54]
assert counts.numpy().tolist() == [2, 1]
hist, edges = labels.histogram(2, range=(0., 4.))
assert hist.numpy().tolist() == [1, 3]
assert edges.numpy().tolist() == [0., 2., 4.]
```

- `bincount` takes a one-dimensional nonnegative integer tensor. The result
  length is at least `minlength`. A label of one billion would require more
  than 7 GiB of dense counts, so Python defaults to `max_bins=16_777_216`
  (128 MiB of result storage). Rust takes the budget explicitly via
  `labels.bincount(minlength, weights, max_bins)`.
- `unique_with_counts` uses storage proportional to the number of distinct
  labels and accepts negative labels. It flattens in logical order and
  returns sorted values and I64 frequencies. Signed zeros form one group,
  as do NaNs, which sort last.
- `histogram(bins=10, range=None, weights=None)` computes equal-width F64
  edges over all elements. Bins exclude their upper edge except for the
  final bin. Nonfinite and out-of-range observations are ignored. The
  inferred range uses finite extrema, expands constant values by 0.5 on
  each side and defaults to [0, 1] without finite observations. Edges
  must be distinct in F64. Use `unique_with_counts` for exact I64 keys.
- Both binning operations return I64 counts or F64 sums when supplied
  same-shaped weights. Weighted accumulation follows logical input order.
