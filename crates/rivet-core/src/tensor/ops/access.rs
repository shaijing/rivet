use crate::BufferView;
use crate::tensor::ops::Eager;
use crate::tensor::{ExclusiveTensor, Tensor, Tensor_, TensorId, TensorRepr};
use crate::{DType, Error, LayoutRef, Result, TensorElement};
use crate::{Storage, StorageLayout};
use crate::{bind, primitives};
use std::sync::Arc;

crate::tensor::ops::define_ops! { Access;
    298: FlattenAll => Tensor::flatten_all, Composite, Fixed(1) -> Tensor [] => view eager(shared all) host(all) jvp(Linear) ir(Plain "rivet.flatten_all") lowering(StableHlo);
}

/// Validated, read-only CPU tensor metadata. The pointer is valid only while
/// the source tensor's storage stays alive.
#[derive(Debug, Clone, Copy)]
pub struct CpuTensorView<'a> {
    pub base: *const u8,
    pub byte_offset: usize,
    pub dims: &'a [usize],
    /// Strides in elements.
    pub strides: &'a [usize],
    pub dtype: DType,
    pub elements: usize,
}

/// Shared, dense host memory without a tensor shape or transform history.
/// The private handle always points to a complete host allocation.
#[derive(Clone, Debug)]
pub struct HostBuffer(Arc<rivet_host::HostBuffer>);

impl From<rivet_host::HostBuffer> for HostBuffer {
    fn from(storage: rivet_host::HostBuffer) -> Self {
        Self(Arc::new(storage))
    }
}

impl HostBuffer {
    pub fn storage(&self) -> &rivet_host::HostBuffer {
        &self.0
    }

    /// Borrow the full allocation with a checked dtype and row-major shape.
    pub fn as_buffer_ref<'a, T: crate::BufferElement>(
        &'a self,
        shape: &'a [usize],
    ) -> Result<crate::BufferRef<'a, T>> {
        Ok(crate::BufferRef::from_storage(
            self.storage().view(),
            shape,
        )?)
    }

    /// Create a Host tensor sharing this allocation.
    pub fn to_tensor(&self, shape: impl Into<crate::Shape>) -> Result<Tensor> {
        let shape = shape.into();
        let expected = shape.checked_elem_count()?;
        let actual = self.storage().len();
        if expected != actual {
            return Err(Error::ShapeMismatch { expected, actual });
        }
        Tensor::from_parts_checked(
            Arc::new(Storage::Host(self.0.clone())),
            crate::Layout::contiguous(shape),
            self.storage().dtype(),
            crate::Device::Host,
        )
    }
}

impl Tensor {
    /// Share a complete contiguous Host allocation or CPU import. Otherwise materialize
    /// only this view's logical elements in row-major order on the host.
    pub fn host_buffer(&self) -> Result<HostBuffer> {
        let storage = self.storage_arc()?;
        let layout = self.layout()?;
        if layout.contiguous_offsets() == Some((0, storage.len()))
            && let Some(data) = storage.allocation()
        {
            return Ok(HostBuffer(data));
        }
        let Storage::Host(data) = storage.to_device(layout, &crate::Device::Host)? else {
            unreachable!()
        };
        Ok(HostBuffer(data))
    }

    pub fn cpu_view(&self) -> Result<CpuTensorView<'_>> {
        self.require_concrete()?;
        if !self.device().is_host_accessible() {
            return Err(Error::UnsupportedBackendOperation { op: "cpu_view" });
        }
        let layout = self.layout()?;
        let elements = layout.checked_elem_count()?;
        let byte_offset = if elements == 0 {
            0
        } else {
            let (first, last) = layout.storage_bounds().ok_or(Error::StorageOutOfBounds)?;
            let item_size = self.dtype().size_in_bytes();
            if last >= self.storage_len()
                || last
                    .checked_add(1)
                    .and_then(|end| end.checked_mul(item_size))
                    .is_none()
            {
                return Err(Error::StorageOutOfBounds);
            }
            first
                .checked_mul(item_size)
                .ok_or(Error::StorageOutOfBounds)?
        };
        Ok(CpuTensorView {
            base: self.storage()?.view()?.bytes().as_ptr(),
            byte_offset,
            dims: layout.dims(),
            strides: layout.stride(),
            dtype: self.dtype(),
            elements,
        })
    }

    /// Returns whether no other `Tensor` handle points at this logical tensor
    /// node.
    pub fn is_handle_unique(&self) -> bool {
        Arc::strong_count(&self.0) == 1
    }

    /// Returns whether no other tensor node points at the backing storage.
    ///
    /// This does not rule out `Tensor::clone()` aliases of this same handle;
    /// use [`Self::is_uniquely_owned`] for the complete ownership predicate.
    pub fn is_storage_unique(&self) -> bool {
        let TensorRepr::Concrete(v) = &self.0.repr else {
            return false;
        };
        if let Storage::Host(data) = v.storage.as_ref()
            && Arc::strong_count(data) != 1
        {
            return false;
        }
        if v.storage.resident().is_some_and(|b| !b.is_unique()) {
            return false;
        }
        Arc::strong_count(&v.storage) == 1
    }

    /// Returns whether this handle and its backing storage are both unique.
    ///
    /// This is an observational check for diagnostics and fast paths. An
    /// ownership transfer must use [`Self::try_into_exclusive`] instead of
    /// relying on this result across a later operation.
    pub fn is_uniquely_owned(&self) -> bool {
        self.is_handle_unique() && self.is_storage_unique()
    }

    /// Whether this view is eligible for exclusive access, independent of
    /// outstanding aliases. Only try_into_exclusive proves unique ownership.
    pub fn supports_exclusive(&self) -> bool {
        let TensorRepr::Concrete(value) = &self.0.repr else {
            return false;
        };
        value.storage.can_transfer_exclusively()
            && value.layout(self.spec()).is_provably_non_overlapping()
    }

    /// Atomically takes exclusive ownership of this tensor's backing storage.
    ///
    /// The operation uses `Arc::try_unwrap` for both reference-counted layers,
    /// so a concurrent clone or a view alias cannot pass a check-then-transfer
    /// race. Read-only or otherwise non-transferable storage is also rejected.
    pub fn try_into_exclusive(self) -> std::result::Result<ExclusiveTensor, Self> {
        if !self.supports_exclusive() {
            return Err(self);
        }

        let tensor = match Arc::try_unwrap(self.0) {
            Ok(tensor) => tensor,
            Err(inner) => return Err(Self(inner)),
        };
        let Tensor_ { id, spec, repr } = tensor;
        match repr.try_into_exclusive() {
            Ok(value) => Ok(ExclusiveTensor { spec, value }),
            Err(repr) => Err(Self(Arc::new(Tensor_ { id, spec, repr }))),
        }
    }

    pub fn id(&self) -> TensorId {
        self.0.id
    }

    pub fn dtype(&self) -> DType {
        self.spec().dtype
    }

    pub fn device(&self) -> &crate::Device {
        &self.spec().device
    }

    /// The physical addressing contract. Abstract tensors have no storage.
    pub fn storage_layout(&self) -> Result<StorageLayout<'_>> {
        let value = self.backing()?;
        if value.storage.device().is_host_accessible() {
            Ok(StorageLayout::Strided(value.layout(self.spec())))
        } else {
            Ok(StorageLayout::Opaque)
        }
    }

    /// Logical element addressing. For opaque storage the strides refer to
    /// the row-major value sequence, never to the physical device allocation.
    pub fn layout(&self) -> Result<LayoutRef<'_>> {
        self.backing().map(|value| value.layout(self.spec()))
    }

    pub fn shape(&self) -> &crate::Shape {
        &self.spec().shape
    }

    pub fn dims(&self) -> &[usize] {
        self.spec().dims()
    }

    /// Returns the size of one dimension.
    pub fn dim(&self, dim: usize) -> Result<usize> {
        self.dims().get(dim).copied().ok_or(Error::InvalidDim {
            dim,
            rank: self.rank(),
        })
    }

    pub fn stride(&self) -> Result<&[usize]> {
        Ok(self.layout()?.stride())
    }

    pub fn rank(&self) -> usize {
        self.shape().rank()
    }

    pub fn elem_count(&self) -> usize {
        self.shape().elem_count()
    }

    /// Number of bytes in the logical tensor represented by this handle.
    pub fn logical_bytes(&self) -> usize {
        self.elem_count()
            .saturating_mul(self.dtype().size_in_bytes())
    }

    /// Number of bytes in the backing allocation, including bytes outside a
    /// view's logical region.
    pub fn storage_bytes(&self) -> usize {
        self.storage_len()
            .saturating_mul(self.dtype().size_in_bytes())
    }

    /// Number of elements in the backing allocation, including elements
    /// outside this view's logical region. Abstract tensors have no allocation.
    pub fn storage_len(&self) -> usize {
        self.0.repr.backing().map_or(0, |v| v.storage.len())
    }

    /// Observe backing identity and liveness without retaining the allocation.
    /// Views return a weak reference to the same storage. Tracers return an empty weak reference.
    pub fn weak_storage(&self) -> std::sync::Weak<Storage> {
        match &self.0.repr {
            TensorRepr::Concrete(v) => Arc::downgrade(&v.storage),
            TensorRepr::Tracer(_) => std::sync::Weak::new(),
        }
    }

    /// Returns the host allocation base address, or null for opaque storage or tracers.
    ///
    /// The pointer is valid only while this tensor keeps the backing storage
    /// alive. For an empty storage it is dangling and must not be dereferenced.
    pub fn storage_base_ptr(&self) -> *const u8 {
        match &self.0.repr {
            TensorRepr::Concrete(v) => v.storage.base_ptr(),
            TensorRepr::Tracer(_) => std::ptr::null(),
        }
    }

    /// Returns the alignment guaranteed for the backing allocation.
    pub fn storage_alignment(&self) -> Result<usize> {
        Ok(self.backing()?.storage.base_alignment())
    }

    /// Returns the guaranteed alignment of this view's first logical element.
    /// A non-zero view offset can reduce alignment even when its backing
    /// allocation remains highly aligned.
    pub fn effective_alignment(&self) -> Result<usize> {
        let value = self.backing()?;
        value.storage.effective_alignment(value.layout(self.spec()))
    }

    /// Returns whether two tensor handles refer to the same backing storage.
    pub fn same_storage(&self, other: &Self) -> bool {
        let (Ok(a), Ok(b)) = (self.0.repr.backing(), other.0.repr.backing()) else {
            return false;
        };
        if let (Some(a), Some(b)) = (a.storage.resident(), b.storage.resident()) {
            if a.same_allocation(b) {
                return true;
            }
        }
        Arc::ptr_eq(&a.storage, &b.storage)
            || matches!((a.storage.allocation(),b.storage.allocation()),(Some(x),Some(y)) if Arc::ptr_eq(&x,&y))
    }

    pub fn is_contiguous(&self) -> bool {
        self.0
            .repr
            .backing()
            .is_ok_and(|v| v.layout(self.spec()).is_contiguous())
    }

    pub fn is_fortran_contiguous(&self) -> bool {
        self.0
            .repr
            .backing()
            .is_ok_and(|v| v.layout(self.spec()).is_fortran_contiguous())
    }

    pub fn strided_index(&self) -> Result<crate::StridedIndex<'_>> {
        Ok(self.layout()?.strided_index())
    }

    /// Extracts values in logical row-major order, independent of the view's
    /// physical storage order.
    pub fn to_vec<T: TensorElement>(&self) -> Result<Vec<T>> {
        self.require_concrete()?;
        logical_values(self.storage()?.as_slice::<T>()?, self.layout()?)
    }

    /// Visits values in logical row-major order without allocating a second
    /// vector for a view. The callback only receives copied values, so it
    /// cannot mutate or retain a reference to tensor storage.
    pub fn for_each<T, F>(&self, mut f: F) -> Result<()>
    where
        T: TensorElement,
        F: FnMut(T),
    {
        for value in self.to_vec::<T>()? {
            f(value);
        }
        Ok(())
    }

    /// Borrows CPU storage and the tensor layout for the duration of a callback.
    pub fn with_host_storage<R>(
        &self,
        f: impl FnOnce(BufferView<'_>, LayoutRef<'_>) -> Result<R>,
    ) -> Result<R> {
        self.require_concrete()?;
        let storage = self.storage()?;
        f(storage.view()?, self.layout()?)
    }

    /// Reads one element from a rank-1 tensor without constructing a scalar
    /// view or allocating a temporary vector.
    pub fn read_scalar_at<T: TensorElement>(&self, index: usize) -> Result<T> {
        self.require_concrete()?;
        if self.rank() != 1 {
            return Err(Error::InvalidRank {
                expected: 1,
                actual: self.rank(),
            });
        }
        if index >= self.dims()[0] {
            return Err(Error::StorageOutOfBounds);
        }
        let physical_index = self
            .layout()?
            .start_offset()
            .checked_add(
                index
                    .checked_mul(self.stride()?[0])
                    .ok_or(Error::StorageOutOfBounds)?,
            )
            .ok_or(Error::StorageOutOfBounds)?;
        self.storage()?
            .as_slice::<T>()?
            .get(physical_index)
            .copied()
            .ok_or(Error::StorageOutOfBounds)
    }

    pub fn to_vec0<T: TensorElement>(&self) -> Result<T> {
        self.to_scalar()
    }

    /// Extracts the only value from a rank-0 tensor.
    pub fn to_scalar<T: TensorElement>(&self) -> Result<T> {
        if self.rank() != 0 {
            return Err(Error::InvalidRank {
                expected: 0,
                actual: self.rank(),
            });
        }
        self.to_vec()?
            .into_iter()
            .next()
            .ok_or(Error::StorageOutOfBounds)
    }

    pub fn to_vec1<T: TensorElement>(&self) -> Result<Vec<T>> {
        if self.rank() != 1 {
            return Err(Error::InvalidRank {
                expected: 1,
                actual: self.rank(),
            });
        }
        self.to_vec()
    }

    pub fn to_vec2<T: TensorElement>(&self) -> Result<Vec<Vec<T>>> {
        if self.rank() != 2 {
            return Err(Error::InvalidRank {
                expected: 2,
                actual: self.rank(),
            });
        }
        let values = self.to_vec::<T>()?;
        let width = self.dims()[1];
        let mut rows = output_vec(self.dims()[0])?;
        if width == 0 {
            rows.resize_with(self.dims()[0], Vec::new);
        } else {
            rows.extend(values.chunks(width).map(ToOwned::to_owned));
        }
        Ok(rows)
    }

    pub fn to_vec3<T: TensorElement>(&self) -> Result<Vec<Vec<Vec<T>>>> {
        if self.rank() != 3 {
            return Err(Error::InvalidRank {
                expected: 3,
                actual: self.rank(),
            });
        }
        let values = self.to_vec::<T>()?;
        let [dim0, dim1, dim2] = self.dims() else {
            unreachable!("rank was checked above");
        };
        let mut output = output_vec(*dim0)?;
        let mut offset = 0usize;
        for _ in 0..*dim0 {
            let mut rows = output_vec(*dim1)?;
            for _ in 0..*dim1 {
                let end = offset.checked_add(*dim2).ok_or(Error::StorageOutOfBounds)?;
                rows.push(
                    values
                        .get(offset..end)
                        .ok_or(Error::StorageOutOfBounds)?
                        .to_vec(),
                );
                offset = end;
            }
            output.push(rows);
        }
        Ok(output)
    }

    pub fn flatten_all(&self) -> Result<Self> {
        bind(primitives::FlattenAll, [self], ())
    }

    pub(in crate::tensor) fn with_storage<R>(
        &self,
        f: impl FnOnce(&Storage, LayoutRef<'_>) -> Result<R>,
    ) -> Result<R> {
        self.require_concrete()?;
        f(self.storage()?, self.layout()?)
    }

    fn backing(&self) -> Result<&crate::tensor::ConcreteTensor> {
        self.0.repr.backing().map_err(|id| {
            if crate::TransformContext::contains(id) {
                Error::AbstractTracer(id)
            } else {
                Error::InactiveTracer(id)
            }
        })
    }

    pub(super) fn storage_arc(&self) -> Result<&Arc<Storage>> {
        self.require_concrete()?;
        Ok(&self.backing()?.storage)
    }

    pub(crate) fn storage(&self) -> Result<&Storage> {
        Ok(self.storage_arc()?.as_ref())
    }
}

// Broadcast views and nested vectors for empty shapes may require more
// bytes than a Vec can address, even when the source storage is tiny.
fn output_vec<T>(len: usize) -> Result<Vec<T>> {
    let mut output = Vec::new();
    output
        .try_reserve_exact(len)
        .map_err(|_| Error::AllocationFailed {
            bytes: len.saturating_mul(size_of::<T>()),
            alignment: align_of::<T>(),
        })?;
    Ok(output)
}

fn logical_values<T: Copy>(values: &[T], layout: LayoutRef<'_>) -> Result<Vec<T>> {
    if let Some((start, end)) = layout.contiguous_offsets() {
        return values
            .get(start..end)
            .map(ToOwned::to_owned)
            .ok_or(Error::StorageOutOfBounds);
    }
    let indices = layout.strided_index();
    let mut output = output_vec(indices.len())?;
    for index in indices {
        output.push(*values.get(index).ok_or(Error::StorageOutOfBounds)?);
    }
    Ok(output)
}

impl Eager<[&Tensor; 1], ()> for primitives::FlattenAll {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (): ()) -> Result<Self::Output> {
        this.reshape(vec![this.elem_count()])
    }
}
