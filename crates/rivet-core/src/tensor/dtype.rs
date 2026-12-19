pub use rivet_host::{DType, WithDType};

/// Scalar types that can be read and written by the built-in tensor backends.
pub trait TensorElement: WithDType + crate::cpu_kernels::CpuElement {}
impl<T: WithDType + crate::cpu_kernels::CpuElement> TensorElement for T {}
