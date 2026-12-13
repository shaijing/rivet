//! Device code for Rivet's eager CUDA kernels.
//!
//! The host runtime consumes PTX through `eager_ptx`. This crate does not
//! manage CUDA contexts, streams, device memory, or tensor dispatch.

#[cfg(feature = "nvrtc")]
use std::sync::OnceLock;

/// Returns the eager module's PTX, compiled once per process on first use.
/// The loader owns the per-context CUDA module cache.
#[cfg(feature = "nvrtc")]
pub fn eager_ptx() -> Result<&'static str, &'static str> {
    use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts, sys};

    static PTX: OnceLock<Result<String, String>> = OnceLock::new();
    PTX.get_or_init(|| {
        // SAFETY: this probes the vendor library before calling its bindings.
        if !unsafe { sys::is_culib_present() } {
            return Err("NVRTC is unavailable".into());
        }
        let mut options = CompileOptions {
            fmad: Some(false),
            ..Default::default()
        };
        // Match half::f16::from_f64 on hosts that use F16C.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("f16c") {
            options.options.push("-DRIVET_F16C".into());
        }
        compile_ptx_with_opts(
            concat!(
                include_str!("kernels/layout.cu"),
                "\n",
                include_str!("kernels/cast.cu"),
                "\n",
                include_str!("kernels/elementwise.cu"),
                "\n",
                include_str!("kernels/comparison.cu"),
                "\n",
                include_str!("kernels/reduction.cu")
            ),
            options,
        )
        .map(|ptx| ptx.to_src())
        .map_err(|error| format!("{error:?}"))
    })
    .as_deref()
    .map_err(String::as_str)
}
