use std::{borrow::Cow, sync::Arc};

use rivet_pjrt::{BufferSpec, PjrtBuffer, PjrtView};

use crate::backend::xla::{
    VIEWS, ViewKey, client, cpu_client, pjrt_dtype, tensor_dtype, view_inputs,
};
use crate::{DType, Device, Error, LayoutRef, Result, TensorElement};

/// Rivet layout and dtype operations over a PJRT view.
pub(crate) trait PjrtViewExt: Sized {
    fn from_device_buffer(buffer: PjrtBuffer) -> Result<Self>;
    fn upload(data: &[u8], dtype: DType, dims: &[usize], device: Device) -> Result<Self>;
    fn import<T: TensorElement>(
        data: crate::AlignedBuffer<T>,
        dims: &[usize],
        device: Device,
    ) -> Result<Self>;
    fn physical_spec(empty: bool, dtype: DType, dims: &[usize]) -> BufferSpec;
    fn device(&self) -> Device;
    fn dtype(&self) -> DType;
    fn cpu_bytes(&self) -> Result<&[u8]>;
    fn base_ptr(&self) -> *const u8;
    fn base_alignment(&self) -> usize;
    fn effective_alignment(&self, layout: LayoutRef<'_>) -> Result<usize>;
    fn as_slice<T: TensorElement>(&self) -> Result<&[T]>;
    fn writable(self) -> std::result::Result<Self, Self>;
    fn bytes_mut(&mut self) -> Result<&mut [u8]>;
    fn can_transfer_exclusively(&self) -> bool;
    fn to_device(&self, layout: LayoutRef<'_>, device: &Device) -> Result<Self>;
    fn dense_buffer(&self, layout: LayoutRef<'_>) -> Result<Cow<'_, PjrtBuffer>>;
    fn borrow_cpu_window(&self, layout: LayoutRef<'_>) -> Result<Option<PjrtBuffer>>;
    fn matches(&self, layout: LayoutRef<'_>) -> bool;
    fn materialize(&self, layout: LayoutRef<'_>, dtype: DType) -> Result<PjrtBuffer>;
    fn copy_view(&self, layout: LayoutRef<'_>, dtype: DType) -> Result<Self>;
    fn copy_all(&self, layout: LayoutRef<'_>) -> Result<Self>;
}

impl PjrtViewExt for PjrtView {
    fn from_device_buffer(buffer: PjrtBuffer) -> Result<Self> {
        buffer.spec().byte_len().map_err(Error::Pjrt)?;
        Ok(PjrtView::new(buffer))
    }

    fn upload(data: &[u8], dtype: DType, dims: &[usize], device: Device) -> Result<Self> {
        let spec = Self::physical_spec(data.is_empty(), dtype, dims);
        Self::from_device_buffer(client(device)?.put_bytes(data, spec).map_err(Error::Pjrt)?)
    }

    fn import<T: TensorElement>(
        data: crate::AlignedBuffer<T>,
        dims: &[usize],
        device: Device,
    ) -> Result<Self> {
        if !device.is_cpu() {
            return Self::upload(
                bytemuck::cast_slice(data.as_slice()),
                T::DTYPE,
                dims,
                device,
            );
        }
        let spec = Self::physical_spec(data.is_empty(), T::DTYPE, dims);
        let buffer = client(device)?
            .import_external_buffer(
                Arc::new(data),
                |values| bytemuck::cast_slice(values.as_slice()),
                spec,
            )
            .map_err(Error::Pjrt)?;
        Self::from_device_buffer(buffer)
    }

    fn physical_spec(empty: bool, dtype: DType, dims: &[usize]) -> BufferSpec {
        // PJRT uses signed dimensions. An empty logical view can have
        // inactive dimensions outside that range, so retain its shape in Layout.
        let physical = if empty
            && dims
                .iter()
                .try_fold(dtype.size_in_bytes() as i64, |size, &d| {
                    size.checked_mul(i64::try_from(d.max(1)).ok()?)
                })
                .is_none()
        {
            vec![0]
        } else {
            dims.to_vec()
        };
        BufferSpec {
            dims: physical,
            dtype: pjrt_dtype(dtype),
        }
    }

    fn device(&self) -> Device {
        self.buffer().device().into()
    }
    fn dtype(&self) -> DType {
        tensor_dtype(self.buffer().spec().dtype)
    }
    fn cpu_bytes(&self) -> Result<&[u8]> {
        if !self.device().is_cpu() {
            return Err(Error::UnsupportedBackendOperation { op: "CPU slice" });
        }
        let bytes = self.buffer().cpu_bytes().map_err(Error::Pjrt)?;
        let width = self.dtype().size_in_bytes();
        if !bytes.len().is_multiple_of(width)
            || (!bytes.is_empty() && !bytes.as_ptr().addr().is_multiple_of(width))
        {
            return Err(Error::StorageOutOfBounds);
        }
        Ok(bytes)
    }
    fn base_ptr(&self) -> *const u8 {
        self.cpu_bytes().map_or(std::ptr::null(), <[u8]>::as_ptr)
    }
    fn base_alignment(&self) -> usize {
        if !self.device().is_cpu() {
            return 1;
        }
        if self.is_empty() {
            return crate::HOST_STORAGE_ALIGNMENT;
        }
        let addr = self.base_ptr().addr();
        if addr == 0 {
            1
        } else {
            crate::HOST_STORAGE_ALIGNMENT.min(1usize << addr.trailing_zeros())
        }
    }
    fn effective_alignment(&self, layout: LayoutRef<'_>) -> Result<usize> {
        layout.validate_for_storage(self.len())?;
        let offset = layout
            .start_offset()
            .checked_mul(self.dtype().size_in_bytes())
            .ok_or(Error::StorageOutOfBounds)?;
        if offset == 0 || layout.elem_count() == 0 {
            return Ok(self.base_alignment());
        }
        Ok(self.base_alignment().min(1usize << offset.trailing_zeros()))
    }
    fn as_slice<T: TensorElement>(&self) -> Result<&[T]> {
        let bytes = self.cpu_bytes()?;
        if T::DTYPE != self.dtype() {
            return Err(Error::UnexpectedDType {
                expected: T::DTYPE,
                actual: self.dtype(),
            });
        }
        if bytes.is_empty() {
            return Ok(&[]);
        }
        bytemuck::try_cast_slice(bytes).map_err(|_| Error::StorageOutOfBounds)
    }
    fn writable(mut self) -> std::result::Result<Self, Self> {
        if !self.device().is_cpu() || !self.is_only_view() {
            return Err(self);
        }
        self.detach_weak();
        Ok(self)
    }
    fn bytes_mut(&mut self) -> Result<&mut [u8]> {
        self.cpu_bytes_mut().map_err(Error::Pjrt)
    }
    fn can_transfer_exclusively(&self) -> bool {
        self.device().is_cpu()
    }
    fn to_device(&self, layout: LayoutRef<'_>, device: &Device) -> Result<Self> {
        if self.device() == *device {
            return self.copy_view(layout, self.dtype());
        }
        let dense = self.dense_buffer(layout)?;
        if self.device().is_cpu() {
            return Self::upload(
                dense.cpu_bytes().map_err(Error::Pjrt)?,
                self.dtype(),
                layout.dims(),
                *device,
            );
        }
        let bytes = dense.to_bytes().map_err(Error::Pjrt)?;
        Self::upload(&bytes, self.dtype(), layout.dims(), *device)
    }

    fn dense_buffer(&self, layout: LayoutRef<'_>) -> Result<Cow<'_, PjrtBuffer>> {
        layout.validate_for_storage(self.len())?;
        if self.matches(layout) {
            Ok(Cow::Borrowed(self.buffer()))
        } else {
            Ok(Cow::Owned(self.materialize(layout, self.dtype())?))
        }
    }

    // Bind an aligned, contiguous window of an imported allocation directly
    // to the logical parameter. This keeps dynamic indexing out of fused CPU
    // pixel loops. The original tensor still owns its full physical layout.
    fn borrow_cpu_window(&self, layout: LayoutRef<'_>) -> Result<Option<PjrtBuffer>> {
        let Some((lo, hi)) = layout.contiguous_offsets() else {
            return Ok(None);
        };
        let width = self.dtype().size_in_bytes();
        layout.validate_for_storage(self.len())?;
        if lo == hi || !(lo * width).is_multiple_of(64) || !((hi - lo) * width).is_multiple_of(64) {
            return Ok(None);
        }
        if !self.device().is_cpu() || !self.buffer().is_ready().map_err(Error::Pjrt)? {
            return Ok(None);
        }
        let owner = std::sync::Arc::new(self.buffer().clone());
        owner.cpu_bytes().map_err(Error::Pjrt)?;
        let range = lo * width..hi * width;
        let spec = BufferSpec {
            dims: layout.dims().to_vec(),
            dtype: pjrt_dtype(self.dtype()),
        };
        let window = cpu_client()
            .map_err(Error::Pjrt)?
            .import_external_buffer(
                owner,
                |data| &data.cpu_bytes().expect("pinned CPU window")[range],
                spec,
            )
            .map_err(Error::Pjrt)?;
        Ok(Some(window))
    }

    fn matches(&self, layout: LayoutRef<'_>) -> bool {
        layout.dims() == self.buffer().spec().dims
            && layout.contiguous_offsets() == Some((0, self.len()))
    }

    fn materialize(&self, layout: LayoutRef<'_>, dtype: DType) -> Result<PjrtBuffer> {
        let buffer = self.buffer();
        if layout.checked_elem_count()? > (isize::MAX as usize) / dtype.size_in_bytes() {
            return Err(Error::StorageOutOfBounds);
        }
        let (base, offset) = view_inputs(layout, self.len(), buffer.device().into())?;
        let key = ViewKey {
            device: buffer.device(),
            source: buffer.spec().clone(),
            layout: base,
            dtype,
        };
        let program = VIEWS.get(&key, || -> Result<_> {
            let text =
                crate::ir::view_module(&key.source.dims, self.dtype(), key.layout.as_ref(), dtype)?;
            client(self.device().to_owned())?
                .compile_generated(
                    &text,
                    std::iter::once(layout.elem_count().saturating_mul(dtype.size_in_bytes())),
                )
                .map_err(Error::Pjrt)
        })?;
        let mut outputs = match &offset {
            Some(start) => program.run_refs([buffer, start].into_iter()),
            None => program.run_refs([buffer].into_iter()),
        }
        .map_err(Error::Pjrt)?;
        outputs
            .pop()
            .ok_or_else(|| Error::Ir("missing PJRT view result".into()))
    }

    fn copy_view(&self, layout: LayoutRef<'_>, dtype: DType) -> Result<Self> {
        Self::from_device_buffer(self.materialize(layout, dtype)?)
    }

    fn copy_all(&self, layout: LayoutRef<'_>) -> Result<Self> {
        layout.validate_for_storage(self.len())?;
        let full = crate::Layout::contiguous(self.buffer().spec().dims.as_slice());
        self.copy_view(full.as_ref(), self.dtype())
    }
}
