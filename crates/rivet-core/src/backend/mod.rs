//! Device capabilities describe dtype support, independent of input shapes.
//! PjrtStorage owns the allocation. A transfer reads only logical elements in
//! row-major order and produces independent storage on the destination.

mod definition;
pub(crate) mod dispatch;
pub mod xla;

pub use definition::{KernelDef, KernelSignature};
