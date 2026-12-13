//! NVRTC supplies PTX only. Modules, functions and launches use cuda-core.
use super::{CudaDevice, cuda_error};
#[cfg(feature = "autograd")]
use crate::Error;
use crate::Result;
use cuda_core::{DeviceCopy, Function, LaunchConfig, launch_kernel_on_stream};
#[cfg(feature = "autograd")]
use cudarc::nvrtc::{self, CompileOptions};
use std::{ffi::c_void, marker::PhantomData};

#[cfg(feature = "autograd")]
pub(crate) fn compile(source: &str, options: Vec<String>) -> Result<String> {
    use std::sync::OnceLock;

    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    // SAFETY: probe the vendor library before using dynamic bindings.
    if !*AVAILABLE.get_or_init(|| unsafe { nvrtc::sys::is_culib_present() }) {
        return Err(Error::Cuda("NVRTC is unavailable".into()));
    }
    nvrtc::compile_ptx_with_opts(
        source,
        CompileOptions {
            fmad: Some(false),
            options,
            ..Default::default()
        },
    )
    .map(|ptx| ptx.to_src())
    .map_err(cuda_error)
}

// CUDA copies each argument value during submission. Keep the host values
// borrowed until then, including the u64 addresses of device buffers.
#[derive(Default)]
pub(crate) struct Params<'a> {
    raw: Vec<*mut c_void>,
    lifetime: PhantomData<&'a ()>,
}
impl<'a> Params<'a> {
    pub(crate) fn arg<T: DeviceCopy>(&mut self, value: &'a T) -> &mut Self {
        self.raw.push(std::ptr::from_ref(value).cast_mut().cast());
        self
    }

    /// SAFETY: the caller checks the kernel ABI, extents, stream ordering
    /// and the lifetime of every allocation referenced by device address.
    pub(crate) unsafe fn launch(
        mut self,
        device: &CudaDevice,
        f: &Function,
        cfg: LaunchConfig,
    ) -> Result<()> {
        unsafe {
            launch_kernel_on_stream(
                f,
                cfg.grid_dim,
                cfg.block_dim,
                cfg.shared_mem_bytes,
                device.stream(),
                &mut self.raw,
            )
        }
        .map_err(cuda_error)?;
        device.count_kernel();
        Ok(())
    }
}

#[cfg(feature = "autograd")]
pub(crate) unsafe fn launch_pointers(
    device: &CudaDevice,
    f: &Function,
    n: usize,
    pointers: &[u64],
) -> Result<()> {
    let mut params = Params::default();
    for ptr in pointers {
        params.arg(ptr);
    }
    // SAFETY: the generated program checks all pointer arguments at its call site.
    unsafe {
        params.launch(
            device,
            f,
            LaunchConfig {
                grid_dim: (n.div_ceil(256).min(65535) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            },
        )
    }
}
