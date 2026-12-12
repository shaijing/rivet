//! NVIDIA host runtime. cudarc still owns the streams used by tensor storage,
//! library handles and kernel launches. Both APIs enqueue on the same stream.
use super::{Counters, CudaDevice, CudaEvent, cuda_error};
use crate::{Error, Result};
use cuda_core::{Context, IntoResult, Stream, sys};
use cudarc::driver::{CudaContext, CudaStream};
use std::sync::Arc;

pub(super) use cuda_core::Event;

pub(super) fn count() -> Result<usize> {
    if let Some(err) = sys::cuda_driver_load_error() {
        return Err(Error::Cuda(format!("could not load CUDA driver: {err}")));
    }
    Ok(Context::device_count().map_err(cuda_error)? as usize)
}

pub(super) fn is_complete(event: &Event) -> Result<bool> {
    event.query().map_err(cuda_error)
}

impl CudaDevice {
    pub(super) fn open(ordinal: usize) -> Result<Self> {
        // Both libraries retain the primary context independently. Neither
        // may take ownership of the other's raw context or destroy it.
        let context = Context::new(ordinal).map_err(cuda_error)?;
        let storage = CudaContext::new(ordinal).map_err(cuda_error)?;
        let stream = storage.new_stream().map_err(cuda_error)?;
        Self::from_stream(&context, stream, Arc::default())
    }

    fn from_stream(
        context: &Arc<Context>,
        stream: Arc<CudaStream>,
        counters: Arc<Counters>,
    ) -> Result<Self> {
        if context.cu_ctx() != stream.context().cu_ctx().cast() {
            return Err(Error::DeviceMismatch);
        }
        // SAFETY: the stream belongs to the verified primary context. The
        // owner token retains it until the last NVIDIA stream wrapper drops.
        let runtime = unsafe {
            Stream::borrow_with_owner(stream.cu_stream().cast(), context, stream.clone())
        };
        Ok(Self {
            runtime,
            stream,
            counters,
        })
    }

    pub fn ordinal(&self) -> usize {
        self.runtime.context().ordinal()
    }

    pub fn name(&self) -> Result<String> {
        self.runtime.context().name().map_err(cuda_error)
    }

    pub fn fork(&self) -> Result<Self> {
        let stream = self.stream.fork().map_err(cuda_error)?;
        Self::from_stream(self.runtime.context(), stream, self.counters.clone())
    }

    pub(super) fn record(&self) -> Result<Event> {
        self.context().check_err().map_err(cuda_error)?;
        let event = self
            .runtime
            .context()
            .new_event_with_flags(None)
            .map_err(cuda_error)?;
        event.record(&self.runtime).map_err(cuda_error)?;
        Ok(event)
    }

    pub fn wait(&self, event: &CudaEvent) -> Result<()> {
        self.context().check_err().map_err(cuda_error)?;
        if self.runtime.context() == event.inner.context() {
            return self.runtime.wait_event(&event.inner).map_err(cuda_error);
        }
        // Stream::wait_event rejects peer contexts. CUDA permits a stream
        // to wait on an event recorded on another device.
        self.runtime
            .context()
            .bind_to_thread()
            .map_err(cuda_error)?;
        // SAFETY: both handles are retained for this call and the waiting
        // stream's context is current. CUDA retains the queued dependency.
        unsafe { sys::cuStreamWaitEvent(self.runtime.cu_stream(), event.inner.cu_event(), 0) }
            .result()
            .map_err(cuda_error)
    }

    pub(super) fn sync_stream(&self) -> Result<()> {
        self.context().check_err().map_err(cuda_error)?;
        self.runtime.synchronize().map_err(cuda_error)
    }
}
