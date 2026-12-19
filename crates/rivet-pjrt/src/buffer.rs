use std::sync::{
    Arc, Mutex, OnceLock, Weak,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

use ryft_pjrt::{Buffer, BufferType, ExecutionFence, Layout, TiledLayout};

use crate::{Error, PjrtClient, PjrtDevice, Result};

// PJRT requires external reference count changes on the same buffer to be
// serialized. This lock is taken only on first access and release.
static EXTERNAL_REFS: Mutex<()> = Mutex::new(());

macro_rules! types {
    ($($variant:ident: $width:literal),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
        pub enum PjrtDType { $($variant,)+ }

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
pub(super) enum Metadata {
    Owned(BufferSpec),
    ExternalReadOnly(BufferSpec),
    Output(Arc<[BufferSpec]>, usize),
}

impl Metadata {
    fn spec(&self) -> &BufferSpec {
        match self {
            Self::Owned(spec) | Self::ExternalReadOnly(spec) => spec,
            Self::Output(outputs, i) => &outputs[*i],
        }
    }
}

// Keep the spec, readiness and one CPU pin shared across views and exports.
// Allocation ownership stays directly on the Arc passed to ExecutionInput.
struct BufferState {
    pinned: OnceLock<usize>,
    client_counter: AtomicUsize,
    submitted: AtomicBool,
    fence: ExecutionFence,
    target: PjrtClient,
    metadata: Metadata,
}

#[derive(Clone)]
pub struct PjrtBuffer {
    inner: Option<Arc<Buffer<'static>>>,
    state: Option<Arc<BufferState>>,
    pub(super) recyclable: bool,
}

impl std::fmt::Debug for PjrtBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PjrtBuffer")
            .field("device", &self.device())
            .field("spec", self.spec())
            .finish()
    }
}

impl PjrtBuffer {
    /// Number of elements in the physical allocation.
    pub fn len(&self) -> usize {
        self.spec().byte_len().expect("verified PJRT spec") / self.spec().dtype.size_in_bytes()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Dissociate weak observers without moving the underlying PJRT buffer.
    /// If an upgrade wins the race, the write path will copy the allocation.
    pub fn detach_weak(&mut self) {
        if Arc::weak_count(self.inner()) > 0 {
            let inner = self.inner.take().expect("live PJRT handle");
            self.inner = Some(match Arc::try_unwrap(inner) {
                Ok(buffer) => Arc::new(buffer),
                Err(shared) => shared,
            });
        }
    }

    /// A word shared by handles of this allocation for client-side accounting.
    /// PJRT never interprets it or relies on it for write or donation safety.
    pub fn client_counter(&self) -> &AtomicUsize {
        &self.state().client_counter
    }

    fn can_write(&mut self) -> bool {
        Arc::get_mut(self.inner.as_mut().expect("live PJRT handle")).is_some()
            && matches!(self.state().metadata, Metadata::Owned(_))
            && !self.state().submitted.load(Ordering::Acquire)
    }

    /// Return a private upload if snapshots, external ownership or prior
    /// submission prevent this handle from being written in place.
    pub fn cpu_write_copy(&mut self) -> Result<Option<Self>> {
        if self.device() != PjrtDevice::Cpu {
            return Err(Error::Signature("expected CPU buffer"));
        }
        self.detach_weak();
        if self.can_write() {
            return Ok(None);
        }
        self.state()
            .target
            .put_bytes(self.cpu_bytes()?, self.spec().clone())
            .map(Some)
    }

    /// Only a uniquely owned, unsubmitted CPU upload can be mutated.
    pub fn cpu_bytes_mut(&mut self) -> Result<&mut [u8]> {
        if !self.can_write() {
            return Err(Error::Signature(
                "expected a private, unsubmitted CPU buffer",
            ));
        }
        let len = self.cpu_bytes()?.len();
        if len == 0 {
            return Ok(&mut []);
        }
        let ptr = std::ptr::with_exposed_provenance_mut(
            *self.state().pinned.get().expect("pinned CPU buffer"),
        );
        // SAFETY: cpu_bytes validated and pinned the dense allocation. Only
        // this handle owns the completed upload. No executable has consumed it
        // and the mutable borrow prevents export or submission until it ends.
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
    }

    pub fn downgrade(&self) -> WeakPjrtBuffer {
        WeakPjrtBuffer {
            inner: Arc::downgrade(self.inner()),
            state: Arc::downgrade(self.state()),
            recyclable: self.recyclable,
        }
    }
}

#[derive(Clone, Default)]
pub struct WeakPjrtBuffer {
    inner: Weak<Buffer<'static>>,
    state: Weak<BufferState>,
    recyclable: bool,
}

impl WeakPjrtBuffer {
    pub fn ptr_eq(&self, other: &Self) -> bool {
        self.inner.ptr_eq(&other.inner)
    }

    pub fn as_ptr(&self) -> *const () {
        self.inner.as_ptr().cast()
    }
    pub fn strong_count(&self) -> usize {
        self.inner.strong_count()
    }
    pub fn upgrade(&self) -> Option<PjrtBuffer> {
        // Acquire the allocation first so the last state always has a live
        // buffer to unpin, even when upgrade races with destruction.
        let inner = self.inner.upgrade()?;
        let state = self.state.upgrade()?;
        Some(PjrtBuffer {
            inner: Some(inner),
            state: Some(state),
            recyclable: self.recyclable,
        })
    }
}

impl Drop for PjrtBuffer {
    fn drop(&mut self) {
        if let Some(state) = self.release_state()
            && self.recyclable
            && let Some(buffer) = self.inner.take().and_then(Arc::into_inner)
            && matches!(state.fence.is_ready(), Ok(true))
        {
            crate::pool::recycle(state.metadata.spec(), buffer);
        }
    }
}

impl PjrtBuffer {
    fn state(&self) -> &Arc<BufferState> {
        self.state.as_ref().expect("live PJRT state")
    }

    pub(super) fn inner(&self) -> &Arc<Buffer<'static>> {
        self.inner.as_ref().expect("live PJRT handle")
    }
    pub(super) fn into_inner(mut self) -> Arc<Buffer<'static>> {
        self.release_state();
        self.inner.take().expect("live PJRT handle")
    }

    fn release_state(&mut self) -> Option<BufferState> {
        let state = Arc::into_inner(self.state.take()?)?;
        if state.pinned.get().is_some() {
            let _lock = EXTERNAL_REFS.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: the final state owns the single pin acquired in cpu_bytes.
            let _ = unsafe { self.inner().decrease_external_reference_count() };
        }
        Some(state)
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
        if self.state().pinned.get().is_none() {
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
            if self.state().pinned.get().is_none() {
                // SAFETY: serialized pin and unpin. Ownership of this handle
                // excludes donation for the lifetime of any borrowed slice.
                unsafe {
                    buf.increase_external_reference_count()?;
                    match buf.as_ptr() {
                        Ok(p) if !p.is_null() => {
                            let _ = self.state().pinned.set(p.expose_provenance());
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
        let ptr = std::ptr::with_exposed_provenance(
            *self.state().pinned.get().expect("pinned CPU buffer"),
        );
        // SAFETY: CPU PJRT completed the dense allocation, and the pin
        // stays live until exclusive access to this handle is recovered.
        Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
    }

    pub(super) fn mark_submitted(&self) {
        self.state().submitted.store(true, Ordering::Release);
    }

    pub fn spec(&self) -> &BufferSpec {
        self.state().metadata.spec()
    }
    pub fn device(&self) -> PjrtDevice {
        self.state().target.device()
    }
    pub fn is_unique(&self) -> bool {
        Arc::strong_count(self.inner()) == 1
    }

    /// Unique handles to external memory still lack permission to overwrite it.
    pub fn can_donate(&self) -> bool {
        // A weak observer could otherwise acquire a new reader between
        // validation and submission.
        !matches!(self.state().metadata, Metadata::ExternalReadOnly(_))
            && Arc::weak_count(self.inner()) == 0
            && self.is_unique()
    }

    // Unlike the advisory count checks in can_donate, get_mut excludes
    // strong and weak aliases atomically. The caller consumes the handle.
    pub(super) fn validate_donation(&mut self) -> bool {
        !matches!(self.state().metadata, Metadata::ExternalReadOnly(_))
            && Arc::get_mut(self.inner.as_mut().expect("live PJRT handle")).is_some()
    }

    pub fn same_allocation(&self, other: &Self) -> bool {
        Arc::ptr_eq(self.inner(), other.inner())
    }
    pub fn belongs_to(&self, target: &PjrtClient) -> bool {
        std::ptr::eq(self.state().target.client, target.client)
            && self.state().target.id == target.id
    }

    pub fn is_ready(&self) -> Result<bool> {
        Ok(self.state().fence.is_ready()?)
    }

    pub fn block_until_ready(&self) -> Result<()> {
        Ok(self.state().fence.block_until_ready()?)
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
    /// Borrow immutable, dense native-endian bytes without copying on CPU.
    /// The projection must return 64-byte aligned storage for nonempty inputs.
    /// PJRT retains the owner until the last asynchronous use finishes.
    pub fn import_external_buffer<T: Send + Sync + 'static + ?Sized>(
        &self,
        owner: Arc<T>,
        bytes: impl FnOnce(&T) -> &[u8],
        spec: BufferSpec,
    ) -> Result<PjrtBuffer> {
        if self.device() != PjrtDevice::Cpu {
            return Err(Error::Signature("external memory requires CPU"));
        }
        let expected = spec.byte_len()?;
        let data = bytes(&owner);
        if expected != data.len() {
            return Err(Error::ByteLength {
                expected,
                actual: data.len(),
            });
        }
        if data.is_empty() {
            return self.upload(&[], Metadata::ExternalReadOnly(spec));
        }
        let ptr = data.as_ptr();
        if !ptr.addr().is_multiple_of(64) {
            return Err(Error::Signature(
                "external memory requires 64-byte alignment",
            ));
        }
        let device = self.client.lookup_device(self.id)?;
        let desc = ryft_pjrt::BufferSpecification::new(spec.dtype.element(), spec.dimensions());
        // SAFETY: the slice borrows the stable Arc allocation. The callback
        // holds it through all plugin reads and the view cannot be donated.
        let buffer = unsafe {
            self.client.borrowed_on_device_buffer(
                ptr.cast_mut().cast(),
                move || drop(owner),
                desc,
                device,
                None,
            )
        }?;
        let fence = ExecutionFence::new(vec![buffer.ready()?]);
        self.device().track(&fence);
        self.wrap(buffer, Metadata::ExternalReadOnly(spec), fence)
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
        self.upload(data, Metadata::Owned(spec))
    }

    fn upload(&self, data: &[u8], metadata: Metadata) -> Result<PjrtBuffer> {
        let spec = metadata.spec();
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
        self.wrap(buffer, metadata, fence)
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
        spec.byte_len()?;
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
            inner: Some(Arc::new(buffer)),
            recyclable: false,
            state: Some(Arc::new(BufferState {
                pinned: OnceLock::new(),
                client_counter: AtomicUsize::new(0),
                submitted: AtomicBool::new(false),
                fence,
                target: self.clone(),
                metadata,
            })),
        })
    }
}
