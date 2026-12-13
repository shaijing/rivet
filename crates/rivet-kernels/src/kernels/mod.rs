//! Shared view ABI and entry points for eager CUDA kernels.

pub mod cast;
pub mod comparison;
pub mod elementwise;
pub mod indexing;
pub mod layout;
pub mod math;
pub mod optim;
pub mod ordering;
pub mod padding;
pub mod reduction;
pub mod spectral;
pub mod ternary;

mod device;
pub use device::View;
use device::position;
