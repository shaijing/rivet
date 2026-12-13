//! One primary context and a non-blocking cuda-core stream per device handle.
use super::{CudaDevice, CudaEvent};
use crate::cuda_backend::cuda_error;
use crate::{Error, Result};
use cuda_core::{Context, IntoResult, sys};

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
        let context = Context::new(ordinal).map_err(cuda_error)?;
        let stream = context.new_stream().map_err(cuda_error)?;
        let mut pools = 0;
        // SAFETY: the retained primary context identifies a valid device.
        unsafe {
            sys::cuDeviceGetAttribute(
                &mut pools,
                sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED,
                context.cu_device(),
            )
        }
        .result()
        .map_err(cuda_error)?;
        Ok(Self {
            stream,
            async_alloc: pools != 0,
            counters: Default::default(),
        })
    }

    pub fn ordinal(&self) -> usize {
        self.stream.context().ordinal()
    }

    pub fn name(&self) -> Result<String> {
        self.stream.context().name().map_err(cuda_error)
    }

    pub fn fork(&self) -> Result<Self> {
        let stream = self.stream.fork().map_err(cuda_error)?;
        Ok(Self {
            stream,
            ..self.clone()
        })
    }

    pub(super) fn record(&self) -> Result<Event> {
        self.stream.record_event(None).map_err(cuda_error)
    }

    pub fn wait(&self, event: &CudaEvent) -> Result<()> {
        self.wait_inner(&event.inner)
    }

    pub(in crate::cuda_backend) fn wait_inner(&self, event: &Event) -> Result<()> {
        if self.stream.context() == event.context() {
            return self.stream.wait_event(event).map_err(cuda_error);
        }
        // Stream::wait_event rejects peer contexts. CUDA permits a stream
        // to wait on an event recorded on another device.
        self.stream.context().bind_to_thread().map_err(cuda_error)?;
        // SAFETY: both handles are retained for this call and the waiting
        // stream's context is current. CUDA retains the queued dependency.
        unsafe { sys::cuStreamWaitEvent(self.stream.cu_stream(), event.cu_event(), 0) }
            .result()
            .map_err(cuda_error)
    }

    pub(super) fn sync_stream(&self) -> Result<()> {
        self.context().check_err().map_err(cuda_error)?;
        self.stream.synchronize().map_err(cuda_error)
    }
}
