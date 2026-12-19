//! Rivet strides address logical row-major values. Direct CPU reads require
//! a checked dense physical layout. Accelerator memory stays opaque.

use std::{borrow::Cow, sync::LazyLock};

use once_cell::sync::OnceCell;

use rivet_host::HostBuffer;
use rivet_pjrt::{BufferSpec, PjrtBuffer, PjrtClient, PjrtDType, PjrtDevice};

use crate::{DType, Device, Error, LayoutRef, Result, Storage, Tensor};

mod buffer;
pub mod cache;
#[cfg(feature = "cuda-13")]
mod cuda;
mod diagnostic;
pub(crate) mod vendor_ffi;
pub use crate::backend::xla::vendor_ffi::VendorFfiRegistration;
mod lapack;

mod preflight;
mod primitive;

pub(crate) use crate::backend::xla::primitive::{CompileRule, compiles, supported_dtypes};
pub use crate::backend::xla::primitive::{clear_primitive_cache, primitive_cache_info};
macro_rules! dtype_mapping {
    ($($variant:ident),+) => {
        pub fn pjrt_dtype(dtype: DType) -> PjrtDType {
            match dtype { $(DType::$variant => PjrtDType::$variant,)+ }
        }
        pub fn tensor_dtype(dtype: PjrtDType) -> DType {
            match dtype { $(PjrtDType::$variant => DType::$variant,)+ }
        }
    };
}
dtype_mapping!(U8, U32, I16, I32, I64, F16, BF16, F32, F64);

/// CUDA registrations belong to the plugin shared across device ordinals.
pub fn cuda_client(index: usize) -> rivet_pjrt::Result<PjrtClient> {
    let client = PjrtClient::cuda(index)?;
    #[cfg(feature = "cuda-13")]
    {
        static REGISTERED: OnceCell<()> = OnceCell::new();
        REGISTERED.get_or_try_init(|| cuda::register(&client))?;
    }
    Ok(client)
}

/// Shared CPU runtime for both JIT and eager primitives, including standalone
/// modules exported with the CPU lowering target.
pub fn cpu_client() -> rivet_pjrt::Result<PjrtClient> {
    static CLIENT: OnceCell<PjrtClient> = OnceCell::new();
    CLIENT
        .get_or_try_init(|| -> rivet_pjrt::Result<_> {
            let client = PjrtClient::cpu()?;
            vendor_ffi::register(&client)?;
            Ok(client)
        })
        .cloned()
}

// A full-span view cannot slide. For smaller views even offset zero must
// use the dynamic ABI so the first and subsequent windows share one program.
pub(crate) fn needs_offset(layout: LayoutRef<'_>, len: usize) -> bool {
    layout
        .storage_bounds()
        .is_some_and(|(lo, hi)| hi - lo + 1 < len)
}

fn view_inputs(
    layout: LayoutRef<'_>,
    len: usize,
    device: Device,
) -> Result<(crate::Layout, Option<PjrtBuffer>)> {
    // Validate before removing the offset. DynamicSlice clamps bad starts.
    layout.validate_for_storage(len)?;
    let normalized = crate::Layout::new(layout.shape().clone(), layout.stride().to_vec(), 0)?;
    let offset = if needs_offset(layout, len) {
        let start = i64::try_from(layout.start_offset()).map_err(|_| Error::StorageOutOfBounds)?;
        Some(
            client(device)?
                .put_bytes(
                    &start.to_ne_bytes(),
                    BufferSpec {
                        dims: vec![],
                        dtype: pjrt_dtype(DType::I64),
                    },
                )
                .map_err(Error::Pjrt)?,
        )
    } else {
        None
    };
    Ok((normalized, offset))
}

/// Physical input layouts for one generated CPU executable. Never cache
/// tensor handles or data pointers with the compiled program.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct InputViews(pub(crate) Vec<(usize, Vec<usize>, crate::Layout)>);

impl InputViews {
    /// Borrow physical inputs only when the program needs a view prologue.
    pub fn collect<'a>(
        inputs: impl Iterator<Item = &'a Tensor> + Clone,
    ) -> Result<Option<(Self, Vec<Cow<'a, PjrtBuffer>>)>> {
        if !inputs.clone().any(|x| x.pjrt_buffer().is_err()) {
            return Ok(None);
        }
        let mut views = Vec::new();
        let mut offsets = Vec::new();
        let mut buffers = inputs
            .enumerate()
            .map(|(i, x)| {
                let storage = x.storage()?;
                let layout = x.layout()?;
                let buffer = storage.buffer(layout)?;
                if !storage.matches(layout) {
                    if layout.checked_elem_count()?
                        > (isize::MAX as usize) / x.dtype().size_in_bytes()
                    {
                        return Err(Error::StorageOutOfBounds);
                    }
                    if let Some(window) = storage.borrow_cpu_window(layout)? {
                        return Ok(Cow::Owned(window));
                    }
                    let (base, offset) =
                        view_inputs(layout, storage.len(), buffer.device().into())?;
                    views.push((i, buffer.spec().dims.clone(), base));
                    offsets.extend(offset.map(Cow::Owned));
                }
                Ok(Cow::Borrowed(buffer))
            })
            .collect::<Result<Vec<_>>>()?;
        // Append scalars in view order, after the logical argument list.
        buffers.extend(offsets);
        Ok(Some((Self(views), buffers)))
    }
}

// Cache programs only. Aliases, inputs and execution results stay out of the cache.
#[derive(Clone, PartialEq, Eq)]
struct ViewKey {
    device: PjrtDevice,
    source: BufferSpec,
    layout: crate::Layout,
    dtype: DType,
}

static VIEWS: LazyLock<cache::Cache<ViewKey, rivet_pjrt::PjrtExecutable>> =
    LazyLock::new(cache::Cache::new);

impl From<PjrtDevice> for Device {
    fn from(device: PjrtDevice) -> Self {
        match device {
            PjrtDevice::Cpu => Self::Cpu,
            PjrtDevice::Cuda(i) => Self::Cuda(i),
        }
    }
}

pub(crate) fn synchronize(location: Device) -> Result<()> {
    if location.is_host() {
        return Ok(());
    }
    client(location)?
        .device()
        .synchronize()
        .map_err(Error::Pjrt)
}

pub(crate) fn client(location: Device) -> Result<PjrtClient> {
    Ok(match location {
        Device::Host => return Err(Error::UnsupportedBackendOperation { op: "PJRT client" }),
        Device::Cpu => cpu_client().map_err(Error::Pjrt)?,
        Device::Cuda(index) => cuda_client(index).map_err(Error::Pjrt)?,
    })
}

impl Storage {
    fn buffer(&self, _layout: LayoutRef<'_>) -> Result<&PjrtBuffer> {
        self.resident().ok_or(Error::UnsupportedBackendOperation {
            op: "Host tensor requires an explicit transfer to CPU or CUDA",
        })
    }
    pub(crate) fn upload(
        location: Device,
        host: &HostBuffer,
        layout: LayoutRef<'_>,
    ) -> Result<Self> {
        layout.validate_for_storage(host.len())?;
        let packed;
        let data = if let Some((start, end)) = layout.contiguous_offsets() {
            let width = host.dtype().size_in_bytes();
            host.view()
                .bytes()
                .get(start * width..end * width)
                .ok_or(Error::StorageOutOfBounds)?
        } else {
            packed = host.copy_logical(layout)?;
            packed.view().bytes()
        };
        let spec = BufferSpec {
            dims: layout.dims().to_vec(),
            dtype: pjrt_dtype(host.dtype()),
        };
        Self::from_device_buffer(
            client(location)?
                .put_bytes(data, spec)
                .map_err(Error::Pjrt)?,
        )
    }

    pub(crate) fn download(&self, layout: LayoutRef<'_>) -> Result<Self> {
        layout.validate_for_storage(self.len())?;
        if self.device().is_cpu() {
            return Ok(Storage::from_host(self.view()?.copy_logical(layout)?));
        }
        let host = HostBuffer::from_bytes(
            &self.buffer(layout)?.to_bytes().map_err(Error::Pjrt)?,
            self.dtype(),
        )?;
        let host = if layout.contiguous_offsets() == Some((0, self.len())) {
            host
        } else {
            host.copy_logical(layout)?
        };
        Ok(Storage::from_host(host))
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
        let Some(owner) = self.allocation() else {
            return Ok(None);
        };
        let range = lo * width..hi * width;
        let spec = BufferSpec {
            dims: layout.dims().to_vec(),
            dtype: pjrt_dtype(self.dtype()),
        };
        let window = cpu_client()
            .map_err(Error::Pjrt)?
            .import_external_buffer(owner, |data| &data.view().bytes()[range], spec)
            .map_err(Error::Pjrt)?;
        Ok(Some(window))
    }

    fn matches(&self, layout: LayoutRef<'_>) -> bool {
        self.resident()
            .is_some_and(|b| layout.dims() == b.spec().dims)
            && layout.contiguous_offsets() == Some((0, self.len()))
    }

    fn materialize(&self, layout: LayoutRef<'_>, dtype: DType) -> Result<PjrtBuffer> {
        let buffer = self.buffer(layout)?;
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

    pub(crate) fn copy_view(&self, layout: LayoutRef<'_>, dtype: DType) -> Result<Self> {
        Self::from_device_buffer(self.materialize(layout, dtype)?)
    }

    pub(crate) fn copy_all(&self, layout: LayoutRef<'_>) -> Result<Self> {
        layout.validate_for_storage(self.len())?;
        let full = crate::Layout::contiguous(self.buffer(layout)?.spec().dims.as_slice());
        self.copy_view(full.as_ref(), self.dtype())
    }
}

impl Tensor {
    /// Query just the producer of this XLA tensor, including through views.
    pub fn is_ready(&self) -> Result<bool> {
        self.storage()?
            .resident()
            .map_or(Ok(true), |b| b.is_ready().map_err(Error::Pjrt))
    }

    pub fn block_until_ready(&self) -> Result<()> {
        self.storage()?
            .resident()
            .map_or(Ok(()), |b| b.block_until_ready().map_err(Error::Pjrt))
    }

    /// Wait for the supplied producers without a PJRT device barrier.
    /// Visit the newest output first to avoid waking on each link of a chain.
    /// Finish all waits and report the first error in input order.
    pub fn block_until_ready_many(outputs: &[Tensor]) -> Result<()> {
        let mut result = Ok(());
        for output in outputs.iter().rev() {
            result = output.block_until_ready().and(result);
        }
        result
    }

    /// Share a PJRT allocation without downloading it.
    pub fn from_pjrt_buffer(buffer: PjrtBuffer) -> Result<Self> {
        let shape = buffer.spec().dims.clone().into();
        Self::from_exact_owned_storage(Storage::from_device_buffer(buffer)?, shape)
    }

    /// Borrow a PJRT handle only if it exactly represents the logical tensor.
    pub fn pjrt_buffer(&self) -> Result<&PjrtBuffer> {
        self.require_concrete()?;
        let x = self.storage()?;
        let buffer = x.buffer(self.layout()?)?;
        if !x.matches(self.layout()?) {
            return Err(Error::UnsupportedBackendOperation {
                op: "borrow PJRT view (use to_pjrt_buffer)",
            });
        }
        Ok(buffer)
    }

    /// Share a complete buffer or materialize the logical view on its device.
    pub fn to_pjrt_buffer(&self) -> Result<PjrtBuffer> {
        Ok(self.pjrt_input()?.into_owned())
    }

    // Keep packed views alive through submission. Exact inputs need no
    // additional buffer handle, shape allocation or completion fence.
    fn pjrt_input(&self) -> Result<Cow<'_, PjrtBuffer>> {
        self.require_concrete()?;
        let x = self.storage()?;
        let layout = self.layout()?;
        let buffer = x.buffer(layout)?;
        if x.matches(layout) {
            Ok(Cow::Borrowed(buffer))
        } else {
            Ok(Cow::Owned(x.materialize(layout, x.dtype())?))
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::backend::xla::*;

    #[test]
    fn eager_inputs_borrow_exact_storage_and_pack_views() -> Result<()> {
        let x = Tensor::from_slice(&[1f32, 2., 3., 4.], (2, 2), &Device::Cpu)?;
        let Cow::Borrowed(exact) = x.pjrt_input()? else {
            panic!("unexpected copy of an exact input")
        };
        assert!(std::ptr::eq(exact, x.pjrt_buffer()?));
        let view = x.t()?;
        let Cow::Owned(packed) = view.pjrt_input()? else {
            panic!("a transpose needs its own packed buffer")
        };
        assert!(!packed.same_allocation(exact));
        let result = x.add(&view)?;
        drop((packed, view, x));
        assert_eq!(result.cpu()?.to_vec::<f32>()?, [2., 5., 5., 8.]);
        Ok(())
    }
}
