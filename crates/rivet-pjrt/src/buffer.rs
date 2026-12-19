use crate::{Error, PjrtClient, PjrtDevice, Result};
use rivet_host::HostBuffer;
use ryft_pjrt::{Buffer, BufferType, ExecutionFence, Layout, TiledLayout};
use std::any::Any;
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// Owner of immutable aligned memory that may be borrowed by PJRT.
/// The owner itself is retained until the plugin releases the import.
pub trait HostAllocation: Any + Send + Sync {
    fn host_allocation(&self) -> Option<&HostBuffer>;
}

impl HostAllocation for HostBuffer {
    fn host_allocation(&self) -> Option<&HostBuffer> {
        Some(self)
    }
}

// PJRT requires external reference count changes on the same buffer to be
// serialized. This lock is taken only on first access and release.
static EXTERNAL_REFS: Mutex<()> = Mutex::new(());

macro_rules! types {
    ($($variant:ident: $width:literal),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
        pub enum PjrtDType { $($variant,)+ }

        impl From<rivet_host::DType> for PjrtDType {
            fn from(dtype: rivet_host::DType) -> Self {
                match dtype { $(rivet_host::DType::$variant => Self::$variant,)+ }
            }
        }
        impl From<PjrtDType> for rivet_host::DType {
            fn from(dtype: PjrtDType) -> Self {
                match dtype { $(PjrtDType::$variant => Self::$variant,)+ }
            }
        }

        impl PjrtDType {
            pub fn size_in_bytes(self) -> usize {
                match self { $(Self::$variant => $width,)+ }
            }

            pub(super) fn element(self) -> BufferType {
                match self { $(Self::$variant => BufferType::$variant,)+ }
            }
        }

        pub(super) fn dtype(element: ryft_pjrt::protos::BufferType) -> Result<PjrtDType> {
            match element {
                $(ryft_pjrt::protos::BufferType::$variant => Ok(PjrtDType::$variant),)+
                _ => Err(Error::Signature("unsupported element type or nested tuple")),
            }
        }
    }
}

types! {
    U8: 1, U32: 4, I16: 2, I32: 4, I64: 8,
    F16: 2, BF16: 2, F32: 4, F64: 8,
}

/// Static shape and element type of a dense, row-major host buffer.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BufferSpec {
    pub dims: Vec<usize>,
    pub dtype: PjrtDType,
}

impl BufferSpec {
    pub fn byte_len(&self) -> Result<usize> {
        self.dims
            .iter()
            .try_fold(self.dtype.size_in_bytes(), |size, &dim| {
                if dim > i64::MAX as usize {
                    return Err(Error::Signature("invalid dimension"));
                }
                size.checked_mul(dim)
                    .ok_or(Error::Signature("tensor size overflow"))
            })
    }
    pub(super) fn dimensions(&self) -> Vec<u64> {
        self.dims.iter().map(|&n| n as u64).collect()
    }
}

// Keep static output metadata alive independently of the executable.
// Uploads already own their spec and need no additional allocation.
#[derive(Clone)]
pub(super) enum Metadata {
    Owned(BufferSpec),
    Output(Arc<[BufferSpec]>, usize),
}

impl Metadata {
    fn spec(&self) -> &BufferSpec {
        match self {
            Self::Owned(spec) => spec,
            Self::Output(outputs, i) => &outputs[*i],
        }
    }
}

/// Clones share the same immutable PJRT allocation.
pub struct PjrtBuffer {
    imported: Option<Weak<dyn Any + Send + Sync>>,
    pinned: OnceLock<usize>,
    inner: Option<Arc<Buffer<'static>>>,
    pub(super) recyclable: bool,
    fence: ExecutionFence,
    target: PjrtClient,
    metadata: Metadata,
}

impl Clone for PjrtBuffer {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            imported: self.imported.clone(),
            pinned: OnceLock::new(),
            recyclable: self.recyclable,
            fence: self.fence.clone(),
            target: self.target.clone(),
            metadata: self.metadata.clone(),
        }
    }
}

impl Drop for PjrtBuffer {
    fn drop(&mut self) {
        self.unpin();
        if self.recyclable
            && let Some(buffer) = self.inner.take().and_then(Arc::into_inner)
            && matches!(self.is_ready(), Ok(true))
        {
            crate::pool::recycle(self.spec(), buffer);
        }
    }
}

impl PjrtBuffer {
    pub(super) fn inner(&self) -> &Arc<Buffer<'static>> {
        self.inner.as_ref().expect("live PJRT handle")
    }
    pub(super) fn into_inner(mut self) -> Arc<Buffer<'static>> {
        self.unpin();
        self.inner.take().expect("live PJRT handle")
    }

    fn unpin(&mut self) {
        if self.pinned.take().is_some() {
            let _lock = EXTERNAL_REFS.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: each handle acquires one external reference before
            // publishing its address and releases it before dropping/donating.
            let _ = unsafe { self.inner().decrease_external_reference_count() };
        }
    }

    /// Recover the original owner without retaining an extra strong reference.
    pub fn imported_owner<T: HostAllocation>(&self) -> Option<Arc<T>> {
        self.imported.as_ref()?.upgrade()?.downcast().ok()
    }

    /// Recover a directly imported standalone HostBuffer.
    pub fn imported_host(&self) -> Option<Arc<HostBuffer>> {
        self.imported_owner()
    }

    /// Read dense CPU memory while this handle keeps an external reference.
    /// No device address is ever exposed for a CUDA buffer.
    pub fn cpu_bytes(&self) -> Result<&[u8]> {
        if self.device() != PjrtDevice::Cpu {
            return Err(Error::Signature("expected CPU buffer"));
        }
        let len = self.spec().byte_len()?;
        if len == 0 {
            return Ok(&[]);
        }
        if self.pinned.get().is_none() {
            self.block_until_ready()?;
            let buf = self.inner();
            // The layouts extension only exposes a serialized layout. We
            // need structured strides before borrowing a slice.
            #[allow(deprecated)]
            let layout = buf.layout()?;
            if !matches!(layout,Layout::Tiled(ref tiled) if tiled.tiles().is_empty() && tiled.minor_to_major().iter().copied().eq((0..self.spec().dims.len() as u64).rev()))
                || buf.on_device_size_in_bytes()? < len
                || len > isize::MAX as usize
            {
                return Err(Error::Output("expected a dense row-major CPU buffer"));
            }
            let _lock = EXTERNAL_REFS.lock().unwrap_or_else(|e| e.into_inner());
            if self.pinned.get().is_none() {
                // SAFETY: serialized pin and unpin. Ownership of this handle
                // excludes donation for the lifetime of any borrowed slice.
                unsafe {
                    buf.increase_external_reference_count()?;
                    match buf.as_ptr() {
                        Ok(p) if !p.is_null() => {
                            let _ = self.pinned.set(p.expose_provenance());
                        }
                        result => {
                            buf.decrease_external_reference_count()?;
                            result?;
                            return Err(Error::Output("null CPU allocation"));
                        }
                    }
                }
            }
        }
        let ptr = std::ptr::with_exposed_provenance(*self.pinned.get().expect("pinned CPU buffer"));
        // SAFETY: CPU PJRT completed the dense allocation, and the pin
        // stays live until exclusive access to this handle is recovered.
        Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
    }

    pub fn spec(&self) -> &BufferSpec {
        self.metadata.spec()
    }
    pub fn device(&self) -> PjrtDevice {
        self.target.device()
    }
    pub fn is_unique(&self) -> bool {
        Arc::strong_count(self.inner()) == 1
            && self
                .imported
                .as_ref()
                .is_none_or(|allocation| allocation.strong_count() == 1)
    }
    pub fn same_allocation(&self, other: &Self) -> bool {
        Arc::ptr_eq(self.inner(), other.inner())
    }
    pub fn belongs_to(&self, target: &PjrtClient) -> bool {
        std::ptr::eq(self.target.client, target.client) && self.target.id == target.id
    }

    pub fn is_ready(&self) -> Result<bool> {
        Ok(self.fence.is_ready()?)
    }

    pub fn block_until_ready(&self) -> Result<()> {
        Ok(self.fence.block_until_ready()?)
    }

    /// Download dense row-major bytes in native byte order.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        self.block_until_ready()?;
        let order = (0..self.spec().dims.len() as u64).rev().collect();
        let layout = Layout::Tiled(TiledLayout::new(order, vec![]));
        let bytes = self.inner().copy_to_host(Some(layout))?.r#await()?;
        if bytes.len() != self.spec().byte_len()? {
            return Err(Error::Output("wrong host payload size"));
        }
        Ok(bytes)
    }
}

impl PjrtClient {
    /// Import a read-only aligned CPU allocation. PJRT owns a strong
    /// reference until all asynchronous users have released the view.
    pub fn import_host_buffer<T: HostAllocation>(
        &self,
        owner: Arc<T>,
        spec: BufferSpec,
    ) -> Result<PjrtBuffer> {
        let data = owner
            .host_allocation()
            .ok_or(Error::Signature("expected a host allocation"))?;
        if self.device() != PjrtDevice::Cpu
            || spec.dtype != data.dtype().into()
            || spec.byte_len()? != data.nbytes()
        {
            return Err(Error::Signature(
                "CPU import dtype, shape or device mismatch",
            ));
        }
        if data.is_empty() {
            return self.put_bytes(&[], spec);
        }
        let device = self.client.lookup_device(self.id)?;
        let imported: Weak<dyn Any + Send + Sync> = Arc::<T>::downgrade(&owner);
        let desc = ryft_pjrt::BufferSpecification::new(spec.dtype.element(), spec.dimensions());
        // SAFETY: the initialized aligned buffer is immutable, dense and
        // live through the plugin's deletion callback. CPU views are read-only.
        let buffer = unsafe {
            self.client.borrowed_on_device_buffer(
                data.base_ptr().cast_mut().cast(),
                move || drop(owner),
                desc,
                device,
                None,
            )
        }?;
        let fence = ExecutionFence::new(vec![buffer.ready()?]);
        self.device().track(&fence);
        let mut result = self.wrap(buffer, Metadata::Owned(spec), fence)?;
        result.imported = Some(imported);
        Ok(result)
    }

    /// Upload native-endian row-major data. The source can be dropped on return.
    pub fn put_bytes(&self, data: &[u8], spec: BufferSpec) -> Result<PjrtBuffer> {
        let expected = spec.byte_len()?;
        if expected != data.len() {
            return Err(Error::ByteLength {
                expected,
                actual: data.len(),
            });
        }
        let device = self.client.lookup_device(self.id)?;
        let buffer = self.client.buffer(
            data,
            spec.dtype.element(),
            spec.dimensions(),
            None,
            device,
            None,
        )?;
        let fence = ExecutionFence::new(vec![buffer.ready()?]);
        self.device().track(&fence);
        self.wrap(buffer, Metadata::Owned(spec), fence)
    }

    pub(super) fn wrap(
        &self,
        buffer: Buffer<'static>,
        metadata: Metadata,
        fence: ExecutionFence,
    ) -> Result<PjrtBuffer> {
        if buffer.device()?.id()? != self.id {
            return Err(Error::Output("wrong device"));
        }
        let spec = metadata.spec();
        if buffer.element_type()? != spec.dtype.element()
            || !buffer
                .dimensions()?
                .iter()
                .copied()
                .eq(spec.dims.iter().map(|&d| d as u64))
        {
            return Err(Error::Output("shape or dtype mismatch"));
        }
        Ok(PjrtBuffer {
            imported: None,
            pinned: OnceLock::new(),
            inner: Some(Arc::new(buffer)),
            recyclable: false,
            fence,
            target: self.clone(),
            metadata,
        })
    }
}
