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
