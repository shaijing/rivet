//! Embedded cuda-oxide device code for Rivet's eager CUDA kernels.

/// PTX generated from the Rust kernels in `src/kernels`.
#[cfg(feature = "embedded-ptx")]
pub const EAGER_PTX: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../target/cuda-oxide/rivet_kernels.ptx"
));

/// Rust device kernels compiled by the cuda-oxide toolchain.
#[cfg(feature = "oxide")]
pub mod kernels;

#[cfg(feature = "oxide")]
pub use kernels as device;
