pub use rivet_host::{DType, WithDType};

/// Scalar types that can be read and written by the built-in tensor backends.
pub trait TensorElement: WithDType + crate::host_kernels::HostElement {}
impl<T: WithDType + crate::host_kernels::HostElement> TensorElement for T {}
