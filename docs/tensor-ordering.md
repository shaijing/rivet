# Sorting, selection and robust reductions

Use `sort_with_indices` for every value, `topk_with_indices` for a subset
and `max_with_indices` or `min_with_indices` for one extremum. Indices
are zero-based I64 positions along the selected input axis. The methods
accept all nine input dtypes. Python defaults to the last dimension
and accepts signed axes. Rust takes a `usize` dimension, which can be
obtained with [normalize_axis](tensor-elementwise.md).

## Order and select

```python
from rivet import Tensor

x = Tensor([[6, 7, 7, 1], [3, 9, 4, 8]])
v, i = x.topk_with_indices(2)
assert v.numpy().tolist() == [[7, 7], [9, 8]]
assert i.numpy().tolist() == [[1, 2], [1, 3]]
assert x.gather(i, -1).all_close(v)
assert x.argtopk(2, largest=False, sorted=False)[0].numpy().tolist() == [0, 3]
```

```rust
use rivet_core::{Device, Tensor};

let x = Tensor::from_slice(&[6i32, 7, 7, 1, 3, 9, 4, 8], [2, 4], &Device::Cpu)?;
let (values, indices) = x.topk_with_indices(2, 1, true, true)?;
assert_eq!(indices.to_vec::<i64>()?, [1, 2, 1, 3]);
assert_eq!(values.to_vec::<i32>()?, [7, 7, 9, 8]);
let (mins, positions) = x.min_with_indices(0, true)?;
assert_eq!(mins.dims(), [1, 4]);
assert_eq!(positions.to_vec::<i64>()?, [1, 0, 1, 0]);
```

| Methods in Rust and Python | Result |
| --- | --- |
| `sort(dim, descending)`, `argsort(dim, descending)`, `sort_with_indices(dim, descending)` | Values, positions or both in stable order. Python defaults to ascending. |
| `topk(k, dim, largest, sorted)`, `argtopk(...)`, `topk_with_indices(...)` | Values, positions or both with axis length `k`. Python defaults to the largest values in descending order. |
| `min_with_indices(dim, keepdim)`, `max_with_indices(dim, keepdim)` | One pass returns both the extreme value and the earliest position. The first NaN propagates. |

Both ordering directions place NaNs last. Equal values, including signed
zeros, retain input order. A tie at the K boundary favors earlier positions.
With `sorted=False`, the selected elements appear in their original order.
A zero K yields an empty axis. K above the axis length raises an error.
All results use fresh contiguous storage. Integer comparisons stay exact.

## Median and interpolation

```python
from rivet import Tensor

x = Tensor([4, 2, 7, 1])
value, position = x.median_with_indices()
assert (value.item(), position.item()) == (2, 1)
assert x.quantile(0.5).item() == x.percentile(50).item() == 3.0
```

- `median(dim, keepdim)` picks the lower middle value at zero-based rank
  `(n - 1) // 2`. `median_with_indices` also returns its original position in
  stable order. Both propagate the first NaN.
- `quantile(q, dim, keepdim)` and `percentile(p, dim, keepdim)` interpolate
  linearly at rank `q * (n - 1)` where `q = p / 100`. The valid closed
  intervals are [0, 1] and [0, 100]. Both return F64 values only. Input
  NaNs propagate. Large I64 values can round during F64 conversion.
- Python defaults to `keepdim=False`. Set it to true to retain a length-one axis.
  An empty reduced axis is invalid for extrema, median and quantiles.

## Reductions that skip NaNs

Each of `nan_min`, `nan_max`, `nan_sum` and `nan_mean` takes
`(dim, keepdim)` and retains the input dtype. Floating-point sums and means
accumulate valid values in F64. Infinities participate in arithmetic.
Integer inputs use ordinary integer reduction semantics.

| Floating-point lane | `nan_min` and `nan_max` | `nan_sum` | `nan_mean` |
| --- | --- | --- | --- |
| Some valid entries | Extreme of valid entries | Sum of valid entries | Sum divided by valid count |
| All NaNs | NaN | 0 | NaN |
| Empty | Error | 0 | NaN |

## Small-K measurements

Run `cargo bench -j 12 -p rivet-core --bench topk -- --noplot` with the
default allocator. Each case checks the selected values against a prefix of
the full descending sort. The input is F32 with shape `[32, 4096]`, drawn
with the core generator seeded at 20261212 and values in [0, 1000). These local Criterion
estimates use ten samples, with input generation outside the timed loop.

| Element strides | Full sort | K = 1 | K = 8 | K = 64 |
| --- | ---: | ---: | ---: | ---: |
| [4096, 1] | 7063 µs | 115 µs | 129 µs | 508 µs |
| [1, 32] | 7234 µs | 137 µs | 151 µs | 535 µs |

All four value-only variants used nine Rust allocations per call. The result
payloads were 524,288, 128, 1,024 and 8,192 bytes respectively. For K up
to one eighth of the axis width, selection maintains a bounded heap of K
indices and reuses it for every lane. Larger K uses a partitioned index
buffer. The full sort and K = 8 timings compare different output sizes.
