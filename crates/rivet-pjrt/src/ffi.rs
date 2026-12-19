//! Stateless typed CPU and CUDA custom calls. Device pointers are valid only during the call.

use ryft_pjrt::extensions::ffi::{
    FfiExecutionStage, FfiHandler, FfiHandlerTraits, FfiTypeId, XLA_FFI_CallFrame, XLA_FFI_Error,
};

use crate::{Error, PjrtClient, PjrtDevice, Result};

pub use CpuCallback as CudaCallback;
pub use ryft_pjrt::extensions::ffi::{
    FfiAttribute, FfiBuffer, FfiBufferType, FfiCallFrame, FfiError, FfiExecutionContext, FfiInput,
    FfiOutput, FfiStream, XLA_FFI_Handler as CpuCallback,
};

pub trait CpuHandler {
    const NAME: &'static str;
    fn execute(frame: &FfiCallFrame<'_>) -> std::result::Result<(), FfiError>;
}

/// CUDA buffers are device addresses. Enqueue work on the provided stream.
pub trait CudaHandler {
    const NAME: &'static str;
    fn execute(frame: &FfiCallFrame<'_>, stream: FfiStream) -> std::result::Result<(), FfiError>;
}

macro_rules! trampoline {
    ($name:ident, $handler:ident, |$f:ident| $execute:expr) => {
        unsafe extern "C" fn $name<H: $handler>(raw: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
            // SAFETY: PJRT supplies a live frame. Ryft handles metadata,
            // panic containment and native error ownership.
            unsafe {
                FfiHandler::dispatch(raw, FfiTypeId::UNKNOWN, |$f| {
                    if $f.stage() == FfiExecutionStage::Execution {
                        $execute
                    } else {
                        Ok(())
                    }
                })
            }
        }
    };
}
trampoline!(cpu, CpuHandler, |frame| H::execute(frame));
trampoline!(cuda, CudaHandler, |frame| H::execute(
    frame,
    frame.context()?.stream()?
));

impl PjrtClient {
    /// Register once per process before compiling modules that use this target.
    pub fn register_cpu_handler<H: CpuHandler>(&self) -> Result<()> {
        // SAFETY: this is a static typed XLA FFI trampoline.
        unsafe { self.register_cpu_callback(H::NAME, cpu::<H>) }
    }

    /// Register a native typed FFI entry point with the CPU plugin.
    ///
    /// # Safety
    /// The callback must implement the XLA FFI ABI, handle metadata queries,
    /// be thread safe and remain loaded for the lifetime of the process.
    pub unsafe fn register_cpu_callback(&self, name: &str, callback: CpuCallback) -> Result<()> {
        if name.is_empty() || name.contains('\0') {
            return Err(Error::Signature("invalid CPU FFI handler name"));
        }
        if self.device() != PjrtDevice::Cpu {
            return Err(Error::Signature("CPU FFI requires the CPU plugin"));
        }

        self.client.register_ffi_handler(
            name,
            self.platform_name()?,
            FfiHandler::from(callback),
            FfiHandlerTraits::NONE,
        )?;
        Ok(())
    }
    /// Register once per process before compiling modules that use this target.
    pub fn register_cuda_handler<H: CudaHandler>(&self) -> Result<()> {
        // SAFETY: this is a static typed XLA FFI trampoline.
        unsafe { self.register_cuda_callback(H::NAME, cuda::<H>) }
    }

    /// Register a native typed FFI entry point with the CUDA plugin.
    ///
    /// # Safety
    /// The callback must implement the XLA FFI ABI, handle metadata queries,
    /// be thread safe and remain loaded for the lifetime of the process.
    pub unsafe fn register_cuda_callback(&self, name: &str, callback: CudaCallback) -> Result<()> {
        if name.is_empty() || name.contains('\0') {
            return Err(Error::Signature("invalid CUDA FFI handler name"));
        }
        if !matches!(self.device(), PjrtDevice::Cuda(_)) {
            return Err(Error::Signature("CUDA FFI requires the CUDA plugin"));
        }

        self.client.register_ffi_handler(
            name,
            "CUDA",
            FfiHandler::from(callback),
            FfiHandlerTraits::NONE,
        )?;
        Ok(())
    }
}
