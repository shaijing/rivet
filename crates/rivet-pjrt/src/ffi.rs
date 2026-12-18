//! Stateless typed CPU custom calls. Device pointers are valid only during the call.
use crate::{Error, PjrtClient, PjrtDevice, Result};
pub use ryft_pjrt::extensions::ffi::{
    FfiBuffer, FfiBufferType, FfiCallFrame, FfiError, FfiInput, FfiOutput,
    XLA_FFI_Handler as CpuCallback,
};
use ryft_pjrt::extensions::ffi::{
    FfiExecutionStage, FfiHandler, FfiHandlerTraits, FfiTypeId, XLA_FFI_CallFrame, XLA_FFI_Error,
};

pub trait CpuHandler {
    const NAME: &'static str;
    fn execute(frame: &FfiCallFrame<'_>) -> std::result::Result<(), FfiError>;
}

unsafe extern "C" fn dispatch<H: CpuHandler>(raw: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
    // SAFETY: only registered with PJRT, which supplies a live frame. Ryft
    // handles metadata requests, panic containment and native error ownership.
    unsafe {
        FfiHandler::dispatch(raw, FfiTypeId::UNKNOWN, |frame| {
            if frame.stage() == FfiExecutionStage::Execution {
                H::execute(frame)
            } else {
                Ok(())
            }
        })
    }
}

impl PjrtClient {
    /// Register once per process before compiling modules that use this target.
    pub fn register_cpu_handler<H: CpuHandler>(&self) -> Result<()> {
        // SAFETY: dispatch is a static typed XLA FFI trampoline.
        unsafe { self.register_cpu_callback(H::NAME, dispatch::<H>) }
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
}
