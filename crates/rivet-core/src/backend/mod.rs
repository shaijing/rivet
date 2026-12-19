//! Device capabilities describe dtype support, independent of input shapes.
//! PJRT manages each tensor allocation. A transfer reads only logical elements in
//! row-major order and produces independent storage on the destination.

pub(crate) mod dispatch;
pub mod xla;
