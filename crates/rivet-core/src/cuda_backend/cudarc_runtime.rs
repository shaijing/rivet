//! Runtime for builds without CUDA Toolkit headers.
use super::{CudaDevice, CudaEvent, cuda_error, unavailable};
use crate::Result;
use cudarc::driver::CudaContext;
use std::sync::{Arc, OnceLock};

pub(super) use cudarc::driver::CudaEvent as Event;

fn driver() -> Result<()> {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    // SAFETY: cudarc probes only the installed vendor driver names. It
    // releases the temporary library without retaining function pointers.
    if *AVAILABLE.get_or_init(|| unsafe { cudarc::driver::sys::is_culib_present() }) {
        Ok(())
    } else {
        Err(unavailable("CUDA driver"))
    }
}

pub(super) fn count() -> Result<usize> {
    driver()?;
    Ok(CudaContext::device_count().map_err(cuda_error)? as usize)
}

pub(super) fn is_complete(event: &Event) -> Result<bool> {
    event.context().bind_to_thread().map_err(cuda_error)?;
    event.try_is_complete().map_err(cuda_error)
}

impl CudaDevice {
    pub(super) fn open(ordinal: usize) -> Result<Self> {
        let context = CudaContext::new(ordinal).map_err(cuda_error)?;
        let stream = context.new_stream().map_err(cuda_error)?;
        Ok(Self {
            stream,
            counters: Arc::default(),
        })
    }
    pub fn ordinal(&self) -> usize {
        self.context().ordinal()
    }
    pub fn name(&self) -> Result<String> {
        self.context().name().map_err(cuda_error)
    }
    pub fn fork(&self) -> Result<Self> {
        Ok(Self {
            stream: self.stream.fork().map_err(cuda_error)?,
            counters: self.counters.clone(),
        })
    }
    pub(super) fn record(&self) -> Result<Event> {
        self.stream.record_event(None).map_err(cuda_error)
    }
    pub fn wait(&self, event: &CudaEvent) -> Result<()> {
        self.stream.wait(&event.inner).map_err(cuda_error)
    }
    pub(super) fn sync_stream(&self) -> Result<()> {
        self.stream.synchronize().map_err(cuda_error)
    }
}
