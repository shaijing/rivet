# Tensor slicing, shapes and storage

## Selecting elements

Integer indices remove an axis. A slice keeps its axis and excludes the stop
index. Negative indices count from the end. Use one ellipsis to cover omitted
axes and insert a length-one axis with `None` in Python or `NewAxis` in Rust.

```python
import numpy as np
from rivet import Tensor

x = Tensor.from_numpy(np.arange(36, dtype=np.int32).reshape(2, 6, 3))
y = x[:, 1:5:2, ..., None]
assert y.shape == (2, 2, 3, 1)
assert y.strides == (18, 6, 1, 0)
assert y.same_storage(x)
assert np.shares_memory(y.numpy(), x.numpy())
assert x[-1, 0, 1].shape == ()
```

```rust
use rivet_core::{Device, Tensor, TensorIndex::{Ellipsis, Index, NewAxis, Slice}};

let x = Tensor::arange(0i32, 36, &Device::Cpu)?.reshape([2, 6, 3])?;
let y = x.slice(&[
    Slice { start: None, stop: None, step: 1 },
    Slice { start: Some(1), stop: Some(5), step: 2 },
    Ellipsis,
    NewAxis,
])?;
assert_eq!(y.dims(), &[2, 2, 3, 1]);
assert!(y.same_storage(&x));
assert_eq!(x.slice(&[Index(-1), Index(0), Index(1)])?.to_scalar::<i32>()?, 19);
```

Rivet measures strides in elements. Positive steps share storage. A zero
step raises `ValueError` in Python and returns `Error::ZeroSliceStep` in Rust.
Out-of-range integers and excess axes raise `IndexError`. A slice clips its
bounds to the axis. A single U8 tensor selects matching values. Integer
tensor keys broadcast together and return independent storage.
See [advanced indexing](tensor-advanced.md) for mixed keys and axis order.

Rivet stores unsigned strides. A negative step such as `x[::-1, ::-2]`
selects the required subset first, then flips all reversed axes together
into one fresh contiguous allocation. The copy scales with the number of
selected elements. It also creates independent storage for empty and
single-element results. A slice with an omitted reverse stop includes
element zero, while `x[:-1:-1]` is empty.

## Choosing between view and reshape

Both operations traverse elements in logical row-major order. A view can
split or merge evenly spaced runs, including zero-stride runs, and can
insert or remove singleton dimensions. A run cannot cross gaps between
rows. The same shape retains its original layout.

| Rust | Python | If the output would require a copy |
| --- | --- | --- |
| `x.view((2, 18))?` or `x.view_infer(&[2, -1])?` | `x.view((2, -1))` | Rust returns `Error::IncompatibleView`. Python raises `ValueError`. |
| `x.reshape((2, 18))?` or `x.reshape_infer(&[2, -1])?` | `x.reshape((2, -1))` | Copies logical values into contiguous storage. |

Use at most one `-1`. The remaining dimensions must have a nonzero product
that divides the element count. For an empty tensor, `(-1, 3)` infers
`(0, 3)`. The shape `(0, -1)` is ambiguous. A literal zero always means an
axis of length zero.

```python
stepped = x.reshape((6, 6))[:, 1::2]
assert stepped.view((-1,)).strides == (2,)
transposed = x.transpose(0, 1)
assert not transposed.reshape((-1,)).same_storage(x)
```

## Copying and ownership

| Rust | Python | Allocation and layout |
| --- | --- | --- |
| `copy()` | `copy()` | Copies the full backing allocation and preserves the view offset and strides. |
| `contiguous()` | `contiguous()` | Shares an already contiguous input. Otherwise copies only the logical values into contiguous storage. |
| `force_contiguous()` | `force_contiguous()` | Always copies just the logical values into fresh contiguous storage. |
| `copy_to(&Device::Cpu)` | `copy_to("cpu")` | Copies logical elements into independent contiguous storage on the target device. |
| `to_device(&Device::Cpu)` | `to_device("cpu")` | Shares storage and layout on the same device. CPU is the current device. |
| `to_dtype(dtype)` | `astype(dtype)` | Shares storage and layout for the same dtype. Converting dtype creates contiguous output. |

A small slice can keep a large allocation alive even if it is contiguous.
Compare `storage_bytes` with `logical_bytes` in Python, or call the matching
Rust methods. Use `force_contiguous()` to let a small crop outlive its source
without retaining the full allocation.

```python
tiny = x[0, 0]
assert (tiny.storage_bytes, tiny.logical_bytes) == (144, 12)
assert tiny.contiguous().same_storage(x)
compact = tiny.force_contiguous()
assert compact.storage_bytes == 12
assert not compact.same_storage(x)
```

A read-only NumPy view keeps the source alive. A shared DLPack export
retains a handle until the consumer releases it or the unused capsule is
destroyed. Versioned DLPack marks the export read-only. Legacy consumers
must also treat the data as immutable.

`is_uniquely_owned()` reports a snapshot of Rust handle and storage ownership.
Multiple Python references to the same Python object still refer to a
single Rust handle. Rust's `try_into_exclusive()` checks both ownership
levels during the transfer, returning the original tensor on failure.
A live slice prevents exclusive transfer. An exported PJRT snapshot
keeps its original bytes while the writer receives a private allocation. For empty selections
use `same_storage` to check allocation identity, since there are no
overlapping elements for NumPy to detect.

See [operation examples](tensor-parity.md) for windows, padding, rolling,
reductions and sorting.
