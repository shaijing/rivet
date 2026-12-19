//! PJRT owns the physical layout. Rivet strides address the logical row-major
//! sequence returned by a host transfer, never a device pointer.
mod buffer;
pub mod cache;
#[cfg(feature = "cuda-13")]
mod cuda;
pub(crate) mod dense;
mod diagnostic;
mod host_ffi;
pub use host_ffi::HostFfiRegistration;
pub(crate) use host_ffi::HostOp;
pub(crate) fn in_host_call() -> bool {
    host_ffi::in_host_call()
}
mod lapack;

mod preflight;
mod primitive;
mod trsm;
use crate::host_kernels::CopyLogical;
use crate::host_kernels::HostElement;
use once_cell::sync::OnceCell;
pub(crate) use primitive::{CompileRule, compiles, supported_dtypes};
pub use primitive::{clear_primitive_cache, primitive_cache_info};
use std::{borrow::Cow, sync::LazyLock};

use crate::{DType, Device, Error, HostStorage, HostStorageRef, LayoutRef, Result, Tensor};
use half::{bf16, f16};
use rivet_pjrt::{BufferSpec, PjrtBuffer, PjrtClient, PjrtDType, PjrtDevice};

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
            client.register_cpu_handler::<trsm::Trsm>()?;
            lapack::register(&client)?;
            host_ffi::register(&client)?;
            Ok(client)
        })
        .cloned()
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

macro_rules! buffer_types {
    ($($ty:ident: $variant:ident),+ $(,)?) => {
        fn bytes(storage: HostStorageRef<'_>) -> &[u8] {
            match storage { $(HostStorageRef::$variant(v) => bytemuck::cast_slice(v),)+ }
        }

        fn decode(buffer: &PjrtBuffer) -> Result<HostStorage> {
            let data = buffer.to_bytes().map_err(Error::Pjrt)?;
            let dtype = buffer.spec().dtype;
            let chunks = data.chunks_exact(dtype.size_in_bytes());
            match dtype {
                $(PjrtDType::$variant => <$ty>::into_host_storage_iter(
                    chunks.map(|v| <$ty>::from_ne_bytes(v.try_into().expect("dtype width")))
                ),)+
            }
        }
    }
}
crate::tensor::for_each_dtype!(@list buffer_types);

impl From<PjrtDevice> for Device {
    fn from(device: PjrtDevice) -> Self {
        match device {
            PjrtDevice::Cpu => Self::Cpu,
            PjrtDevice::Cuda(i) => Self::Cuda(i),
        }
    }
}

pub(crate) fn synchronize(location: Device) -> Result<()> {
    client(location)?
        .device()
        .synchronize()
        .map_err(Error::Pjrt)
}

fn client(location: Device) -> Result<PjrtClient> {
    Ok(match location {
        Device::Cpu => cpu_client().map_err(Error::Pjrt)?,
        Device::Cuda(index) => cuda_client(index).map_err(Error::Pjrt)?,
    })
}

/// A CPU allocation can start on the host (data writers) or on PJRT
/// (execution results). Views share both caches. Opaque placements never
/// expose a host pointer. Exclusive writes invalidate the uploaded snapshot.
pub struct PjrtStorage {
    buffer: OnceCell<Box<PjrtBuffer>>,
    host: OnceCell<HostStorage>,
    device: Device,
    len: usize,
}

impl std::fmt::Debug for PjrtStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PjrtStorage")
            .field("device", &self.device)
            .field("len", &self.len)
            .finish()
    }
}
impl PjrtStorage {
    pub fn from_host(host: HostStorage) -> Self {
        Self {
            len: host.len(),
            device: Device::Cpu,
            host: OnceCell::with_value(host),
            buffer: OnceCell::new(),
        }
    }
    fn wrap(buffer: PjrtBuffer) -> Result<Self> {
        let device = buffer.device().into();
        let len =
            buffer.spec().byte_len().map_err(Error::Pjrt)? / buffer.spec().dtype.size_in_bytes();
        Ok(Self {
            buffer: OnceCell::with_value(Box::new(buffer)),
            host: OnceCell::new(),
            device,
            len,
        })
    }
    pub(crate) fn resident(&self) -> Option<&PjrtBuffer> {
        self.buffer.get().map(Box::as_ref)
    }
    pub(crate) fn host(&self) -> Result<&HostStorage> {
        if !self.device.is_host_accessible() {
            return Err(Error::UnsupportedBackendOperation { op: "CPU slice" });
        }
        self.host
            .get_or_try_init(|| decode(self.buffer.get().expect("resident allocation")))
    }
    pub(crate) fn host_mut(&mut self) -> Result<&mut HostStorage> {
        self.host()?;
        self.buffer.take();
        Ok(self.host.get_mut().expect("initialized host mirror"))
    }
    fn buffer(&self, layout: LayoutRef<'_>) -> Result<&PjrtBuffer> {
        self.buffer
            .get_or_try_init(|| {
                let host = self.host()?;
                let dims = if layout.contiguous_offsets() == Some((0, self.len)) {
                    layout.dims().to_vec()
                } else {
                    vec![self.len]
                };
                let spec = BufferSpec {
                    dims,
                    dtype: host.dtype().into(),
                };
                client(Device::Cpu)?
                    .put_bytes(bytes(host.as_ref()), spec)
                    .map(Box::new)
                    .map_err(Error::Pjrt)
            })
            .map(Box::as_ref)
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn device(&self) -> Device {
        self.device.clone()
    }
    pub fn dtype(&self) -> DType {
        self.buffer.get().map_or_else(
            || self.host.get().expect("staged allocation").dtype(),
            |b| b.spec().dtype.into(),
        )
    }

    pub(crate) fn upload(
        location: Device,
        host: &HostStorage,
        layout: LayoutRef<'_>,
    ) -> Result<Self> {
        layout.validate_for_storage(host.len())?;
        let packed;
        let data = if let Some((start, end)) = layout.contiguous_offsets() {
            let width = host.dtype().size_in_bytes();
            bytes(host.as_ref())
                .get(start * width..end * width)
                .ok_or(Error::StorageOutOfBounds)?
        } else {
            packed = host.copy_logical(layout)?;
            bytes(packed.as_ref())
        };
        let spec = BufferSpec {
            dims: layout.dims().to_vec(),
            dtype: host.dtype().into(),
        };
        Self::wrap(
            client(location)?
                .put_bytes(data, spec)
                .map_err(Error::Pjrt)?,
        )
    }

    pub(crate) fn download(&self, layout: LayoutRef<'_>) -> Result<Self> {
        layout.validate_for_storage(self.len)?;
        let host = decode(self.buffer(layout)?)?;
        let host = if layout.contiguous_offsets() == Some((0, self.len)) {
            host
        } else {
            host.copy_logical(layout)?
        };
        Ok(PjrtStorage::from_host(host))
    }

    fn matches(&self, layout: LayoutRef<'_>) -> bool {
        self.resident()
            .is_some_and(|b| layout.dims() == b.spec().dims)
            && layout.contiguous_offsets() == Some((0, self.len))
    }

    fn materialize(&self, layout: LayoutRef<'_>, dtype: DType) -> Result<PjrtBuffer> {
        let buffer = self.buffer(layout)?;
        let key = ViewKey {
            device: buffer.device(),
            source: buffer.spec().clone(),
            layout: layout.to_owned(),
            dtype,
        };
        let program = VIEWS.get(&key, || -> Result<_> {
            let text = crate::ir::view_module(&key.source.dims, self.dtype(), layout, dtype)?;
            client(self.device().to_owned())?
                .compile_generated(
                    &text,
                    std::iter::once(layout.elem_count().saturating_mul(dtype.size_in_bytes())),
                )
                .map_err(Error::Pjrt)
        })?;
        let mut outputs = program
            .run_buffers(std::slice::from_ref(buffer))
            .map_err(Error::Pjrt)?;
        outputs
            .pop()
            .ok_or_else(|| Error::Ir("missing PJRT view result".into()))
    }

    pub(crate) fn copy_view(&self, layout: LayoutRef<'_>, dtype: DType) -> Result<Self> {
        Self::wrap(self.materialize(layout, dtype)?)
    }

    pub(crate) fn copy_all(&self, layout: LayoutRef<'_>) -> Result<Self> {
        layout.validate_for_storage(self.len)?;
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
        Self::from_exact_owned_storage(PjrtStorage::wrap(buffer)?, shape)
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
    use super::*;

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
