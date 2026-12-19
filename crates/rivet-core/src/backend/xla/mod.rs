//! PJRT owns the physical layout. Rivet strides address the logical row-major
//! sequence returned by a host transfer, never a device pointer.
pub mod cache;
#[cfg(feature = "xla-cuda-13")]
mod cuda;
mod kernel;
mod lapack;

mod primitive;
mod trsm;
use super::native::CpuElement;
use once_cell::sync::OnceCell;
pub(crate) use primitive::{CompileRule, compiles, supported_dtypes};
pub use primitive::{clear_primitive_cache, primitive_cache_info};
use std::{borrow::Cow, sync::LazyLock};

use crate::{
    CpuStorage, CpuStorageRef, DType, Device, DeviceLocation, Error, LayoutRef, Result, Storage,
    Tensor,
};
use half::{bf16, f16};
use rivet_pjrt::{BufferSpec, PjrtBuffer, PjrtClient, PjrtDType, PjrtDevice};

/// CUDA registrations belong to the plugin shared across device ordinals.
pub fn cuda_client(index: usize) -> rivet_pjrt::Result<PjrtClient> {
    let client = PjrtClient::cuda(index)?;
    #[cfg(feature = "xla-cuda-13")]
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
            client.register_cpu_handler::<kernel::Kernel>()?;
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
        impl From<DType> for PjrtDType {
            fn from(dtype: DType) -> Self {
                match dtype { $(DType::$variant => Self::$variant,)+ }
            }
        }
        impl From<PjrtDType> for DType {
            fn from(dtype: PjrtDType) -> Self {
                match dtype { $(PjrtDType::$variant => Self::$variant,)+ }
            }
        }

        fn bytes(storage: CpuStorageRef<'_>) -> &[u8] {
            match storage { $(CpuStorageRef::$variant(v) => bytemuck::cast_slice(v),)+ }
        }

        fn decode(buffer: &PjrtBuffer) -> Result<CpuStorage> {
            let data = buffer.to_bytes().map_err(Error::Pjrt)?;
            let dtype = buffer.spec().dtype;
            let chunks = data.chunks_exact(dtype.size_in_bytes());
            match dtype {
                $(PjrtDType::$variant => <$ty>::into_cpu_storage_iter(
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
            PjrtDevice::Cpu => Self::xla_cpu(),
            PjrtDevice::Cuda(i) => Self::xla_cuda(i),
        }
    }
}

pub(crate) fn synchronize(location: DeviceLocation) -> Result<()> {
    client(location)?
        .device()
        .synchronize()
        .map_err(Error::Pjrt)
}

fn client(location: DeviceLocation) -> Result<PjrtClient> {
    Ok(match location {
        DeviceLocation::Cpu => cpu_client().map_err(Error::Pjrt)?,
        DeviceLocation::Cuda(index) => cuda_client(index).map_err(Error::Pjrt)?,
    })
}

/// Immutable PJRT allocation. The handle can be shared across tensors and clients.
pub struct XlaStorage {
    buffer: PjrtBuffer,
    len: usize,
}

impl std::fmt::Debug for XlaStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("XlaStorage")
            .field("device", &self.device())
            .field("spec", self.buffer.spec())
            .finish()
    }
}

impl XlaStorage {
    fn wrap(buffer: PjrtBuffer) -> Result<Storage> {
        let len =
            buffer.spec().byte_len().map_err(Error::Pjrt)? / buffer.spec().dtype.size_in_bytes();
        Ok(Storage::Xla(Box::new(Self { buffer, len })))
    }
    pub fn buffer(&self) -> &PjrtBuffer {
        &self.buffer
    }
    pub(crate) fn len(&self) -> usize {
        self.len
    }
    pub(crate) fn device(&self) -> Device {
        self.buffer.device().into()
    }
    pub(crate) fn dtype(&self) -> DType {
        self.buffer.spec().dtype.into()
    }

    pub(crate) fn upload(
        location: DeviceLocation,
        host: &CpuStorage,
        layout: LayoutRef<'_>,
    ) -> Result<Storage> {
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

    pub(crate) fn download(&self, layout: LayoutRef<'_>) -> Result<Storage> {
        layout.validate_for_storage(self.len)?;
        let host = decode(&self.buffer)?;
        let host = if layout.contiguous_offsets() == Some((0, self.len)) {
            host
        } else {
            host.copy_logical(layout)?
        };
        Ok(Storage::Cpu(host))
    }

    fn matches(&self, layout: LayoutRef<'_>) -> bool {
        layout.dims() == self.buffer.spec().dims
            && layout.contiguous_offsets() == Some((0, self.len))
    }

    fn materialize(&self, layout: LayoutRef<'_>, dtype: DType) -> Result<PjrtBuffer> {
        let key = ViewKey {
            device: self.buffer.device(),
            source: self.buffer.spec().clone(),
            layout: layout.to_owned(),
            dtype,
        };
        let program = VIEWS.get(&key, || -> Result<_> {
            let text = crate::ir::view_module(&key.source.dims, self.dtype(), layout, dtype)?;
            client(self.device().location())?
                .compile_generated(
                    &text,
                    std::iter::once(layout.elem_count().saturating_mul(dtype.size_in_bytes())),
                )
                .map_err(Error::Pjrt)
        })?;
        let mut outputs = program
            .run_buffers(std::slice::from_ref(&self.buffer))
            .map_err(Error::Pjrt)?;
        outputs
            .pop()
            .ok_or_else(|| Error::Ir("missing PJRT view result".into()))
    }

    pub(crate) fn copy_view(&self, layout: LayoutRef<'_>, dtype: DType) -> Result<Storage> {
        Self::wrap(self.materialize(layout, dtype)?)
    }

    pub(crate) fn copy_all(&self, layout: LayoutRef<'_>) -> Result<Storage> {
        layout.validate_for_storage(self.len)?;
        let full = crate::Layout::contiguous(self.buffer.spec().dims.as_slice());
        self.copy_view(full.as_ref(), self.dtype())
    }
}

impl Tensor {
    /// Query just the producer of this XLA tensor, including through views.
    pub fn is_ready(&self) -> Result<bool> {
        if matches!(self.device(), Device::Xla(_)) {
            return self.xla_storage()?.buffer.is_ready().map_err(Error::Pjrt);
        }
        self.require_concrete()?;
        if !self.device().is_native_cpu() {
            return Err(Error::UnsupportedBackendOperation { op: "is_ready" });
        }
        Ok(true)
    }

    pub fn block_until_ready(&self) -> Result<()> {
        if matches!(self.device(), Device::Xla(_)) {
            return self
                .xla_storage()?
                .buffer
                .block_until_ready()
                .map_err(Error::Pjrt);
        }
        self.require_concrete()?;
        self.synchronize()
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
        Self::from_exact_owned_storage(XlaStorage::wrap(buffer)?, shape)
    }

    /// Borrow a PJRT handle only if it exactly represents the logical tensor.
    pub fn pjrt_buffer(&self) -> Result<&PjrtBuffer> {
        let x = self.xla_storage()?;
        if !x.matches(self.layout()?) {
            return Err(Error::UnsupportedBackendOperation {
                op: "borrow PJRT view (use to_pjrt_buffer)",
            });
        }
        Ok(&x.buffer)
    }

    /// Share a complete buffer or materialize the logical view on its device.
    pub fn to_pjrt_buffer(&self) -> Result<PjrtBuffer> {
        Ok(self.pjrt_input()?.into_owned())
    }

    // Keep packed views alive through submission. Exact inputs need no
    // additional buffer handle, shape allocation or completion fence.
    fn pjrt_input(&self) -> Result<Cow<'_, PjrtBuffer>> {
        let x = self.xla_storage()?;
        let layout = self.layout()?;
        if x.matches(layout) {
            Ok(Cow::Borrowed(&x.buffer))
        } else {
            Ok(Cow::Owned(x.materialize(layout, x.dtype())?))
        }
    }

    fn xla_storage(&self) -> Result<&XlaStorage> {
        self.require_concrete()?;
        let Storage::Xla(x) = self.storage()? else {
            return Err(Error::DeviceMismatch);
        };
        Ok(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eager_inputs_borrow_exact_storage_and_pack_views() -> Result<()> {
        let x = Tensor::from_slice(&[1f32, 2., 3., 4.], (2, 2), &Device::xla_cpu())?;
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
