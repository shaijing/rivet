pub use rivet_host::{DType, WithDType};

/// Scalar types that can be read and written by the built-in tensor backends.
pub trait TensorElement: WithDType + rivet_host::HostElement {}
impl<T: WithDType + rivet_host::HostElement> TensorElement for T {}
