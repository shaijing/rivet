# Tensor rearrangement and advanced indexing

## Views, iteration and repetition

Dimensions are zero-based. Python accepts signed axes. In Rust, use
`normalize_axis` for arguments of type `usize`. Axis lists accept signed
positions and reject duplicates after normalization.

| Operation | Behavior |
| --- | --- |
| `split(size, dim)` | Views of at most `size` positions. The final section may be shorter. Zero size is invalid. An empty axis yields no sections. |
| `split_with_sizes(sizes, dim)` | Views of exactly the requested lengths, including empty sections. Lengths must sum to the axis size. |
| `chunk(chunks, dim)` | At most the requested number of balanced sections. |
| `swap_dims(a, b)` | Exchange two axes. |
| `movedim(source, destination)` | Place an axis at a new position. For lists use Rust `movedims` or either spelling in Python. Unselected axes retain their order. |
| `squeeze_dims(dims)` | Remove selected length-one axes. Other selected axes remain. |
| `unsqueeze_dims(dims)` | Insert singleton axes at positions in the final rank. |
| `iter_dim(dim)` | Lazily yield length-one views while retaining the input. Rust iterator items have type `Result<Tensor>`. |
| `repeat_dim(dim, times)` | Tile an entire axis. |
| `repeat_interleave(repeats, dim)` | Repeat each position consecutively. Python accepts a scalar, a sequence or an integer tensor. Rust accepts a scalar or uses `repeat_interleave_counts` with one integer count per position. |
| `roll_dims(shifts, dims)` | Wrap signed 32-bit shifts along distinct axes. Python `roll` also accepts sequences and can broadcast one shift across axes. |

Splitting, moving and inserting axes share storage. Uniform repetition
uses a broadcast view before materializing the result. One repetition
returns the input handle. Multi-axis roll writes one final allocation
and shares the input for empty tensors or whole rotations.

```python
from rivet import Tensor

x = Tensor.arange(6).reshape([2, 3])
assert x.movedim(0, -1).same_storage(x)
assert [p.shape for p in x.split(2, -1)] == [(2, 2), (2, 1)]
assert [p.shape for p in x.iter_dim(0)] == [(1, 3), (1, 3)]
assert x[0].repeat_dim(0, 2).numpy().tolist() == [0, 1, 2, 0, 1, 2]
assert x[0].repeat_interleave([1, 0, 3]).numpy().tolist() == [0, 2, 2, 2]
assert x.roll([1, -1], [0, 1])[0].numpy().tolist() == [4, 5, 3]
```

## Functional updates

`slice_assign(index, source)` and `slice_fill(index, value)` accept basic
slice keys including negative steps, integer axes, ellipses and inserted
axes. The source must have the target dtype and broadcast to the selected
shape. The result is an independent contiguous copy of the original logical
tensor. This preserves the source even when it aliases the destination.

```rust
use rivet_core::{AdvancedIndex, Device, Tensor, TensorIndex};

let x = Tensor::arange(0i32, 6, &Device::Cpu)?.reshape([2, 3])?;
let reverse = TensorIndex::Slice { start: None, stop: None, step: -1 };
let y = x.slice_assign(&[reverse], &x)?;
assert_eq!(y.to_vec::<i32>()?, [3, 4, 5, 0, 1, 2]);
let columns = Tensor::from_slice(&[2i64, 0], 2, &Device::Cpu)?;
let z = x.advanced_index(&[
    AdvancedIndex::Basic(TensorIndex::Ellipsis),
    AdvancedIndex::Tensor(&columns),
])?;
assert_eq!(z.to_vec::<i32>()?, [2, 0, 5, 3]);
```

## Coordinate tensors

The following named methods use nonnegative integer index tensors. They
reject floating-point coordinates. Empty outputs do not read index values.

| Method | Shape and duplicate policy |
| --- | --- |
| `x.take(indexes, dim)` | Replace axis `dim` with all of `indexes.shape`, retaining each requested position in order. Python defaults to axis zero. |
| `x.gather_nd(indexes)` | For indices of shape `[*B, K]`, return `[*B, *x.shape[K:]]`. Each tuple selects the first K axes. K may be zero and cannot exceed the input rank. |
| `x.scatter_nd(indexes, source, add)` | Broadcast the source to the gather shape. Repeated targets use the last assignment in logical order, or sum the original and every update when `add` is true. Python uses keyword-only `add=False`. |
| `x.select_assign(indexes, source, dim)` | Replace complete slices selected by a vector. Broadcast the source to the shape with axis `dim` set to the vector length. The last duplicate wins. |

```python
from rivet import Tensor

x = Tensor.arange(6).reshape([2, 3])
coords = Tensor([[0, 2], [0, 2], [1, 1]])
assert x.gather_nd(coords).numpy().tolist() == [2, 2, 4]
updated = x.scatter_nd(coords, Tensor([3, 4, 5]), add=True)
assert updated.numpy().tolist() == [[0, 1, 9], [3, 9, 5]]
assert x.slice_fill((slice(None), -1), -1)[1, 2].item() == -1
```

## Masks and mixed keys

A single U8 Tensor key invokes [mask_select](tensor-masks.md), using
broadcasting and returning a flat result. For integer advanced indexing use
I16, I32, I64 or U32 tensors. Negative tensor coordinates in bracket syntax
count from the end. Wrap Python index lists in `Tensor` explicitly.

Integer arrays broadcast to one shared shape. Adjacent array and scalar
integer components put that shape at the group's position. If a slice,
ellipsis or inserted axis separates the components, the broadcast shape
moves to the front. All advanced results own contiguous storage. Basic
positive-step slices continue to share storage.

```python
from rivet import Tensor

x = Tensor.arange(24).reshape([2, 3, 4])
i = Tensor([[1], [0]])
j = Tensor([2, 0])
assert x[:, i, j].shape == (2, 2, 2)
assert x[i, :, j].shape == (2, 2, 3)
assert x[x > 20].numpy().tolist() == [21, 22, 23]
```
