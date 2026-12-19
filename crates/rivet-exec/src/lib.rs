#![deny(clippy::unwrap_used)]

//! Stage scheduling and execution infrastructure for Rivet.
//!
//! Pipelines bind their own operators before submitting work to this runtime.

pub mod cache;
pub mod memory;
pub mod physical;
pub mod runtime;
