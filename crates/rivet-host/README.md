# rivet-host

This crate owns the host allocator, 64-byte aligned buffers, dtype metadata
and typed storage for Rivet. It can be used without the tensor runtime, BLAS,
PJRT or a GPU toolkit. Enable the `mimalloc` feature to change the allocator
for these buffers.

```rust
use rivet_host::{AlignedBufferBuilder, HostStorage, HostStorageRef};

fn main() -> rivet_host::Result<()> {
    let mut out = AlignedBufferBuilder::new(4)?;
    out.extend_from_slice(&[1i32, 2])?;
    out.extend_repeated(3, 2)?;
    let storage = HostStorage::from(out.finish()?);
    assert_eq!(storage.nbytes(), 16);
    assert!(matches!(storage.as_ref(), HostStorageRef::I32(&[1, 2, 3, 3])));
    Ok(())
}
```

The builder writes directly to the final allocation. Finishing requires
exactly the specified number of elements. Moving the buffer into
`HostStorage` preserves its address. Use `as_ref()` or `as_mut()` for a
borrowed typed slice. Cloning owned storage copies its data.

`HostBuffer::from(storage)` takes ownership and allows multiple CPU tensors
to share the allocation with `buffer.to_tensor(shape)`. Tensor layouts,
device transfers and numerical kernels live outside this crate.

## Typed buffer views

`BufferRef` borrows a dense row-major slice and its shape. `BufferMut`
borrows an initialized output exclusively. Both constructors validate the
element count, including scalars and zero-sized dimensions. Use
`from_storage` to check the runtime dtype of a borrowed storage variant.

```rust
use rivet_host::{BufferMut, BufferRef};

fn main() -> rivet_host::Result<()> {
    let input = BufferRef::new(&[1f32, 2., 3., 4.], &[2, 2])?;
    let mut data = [0f32; 4];
    let mut output = BufferMut::new(&mut data, &[2, 2])?;
    output.copy_from(input)?;
    output.as_mut_slice()[0] += 1.;
    assert_eq!(output.as_slice(), &[2., 2., 3., 4.]);
    Ok(())
}
```

## Layout and materialization

`HostElement` connects scalar types to aligned storage. Use `zeros` and
`ones` for initialized allocations, or a builder for incremental writes.
`StridedLayoutRef` borrows dimensions and strides in elements, with a
starting offset. `StridedBufferRef::new` validates the reachable storage
span before iteration. A zero stride repeats one value. An empty layout
never reads its offset.

```rust
use rivet_host::{BufferMut, StridedBufferRef, StridedLayoutRef};

fn main() -> rivet_host::Result<()> {
    let layout = StridedLayoutRef::new(&[2, 2], &[1, 2], 1)?;
    let view = StridedBufferRef::new(&[0, 1, 2, 3, 4], layout)?;
    let mut out = [0; 4];
    view.copy_to(BufferMut::new(&mut out, &[2, 2])?)?;
    assert_eq!(out, [1, 3, 2, 4]);
    Ok(())
}
```

`copy_logical` writes into the final aligned allocation. The tensor layer
owns device placement, sharing and the lifetime of borrowed layouts.
