//! Operator binding and runtime scheduling for image pipelines.

mod compile;
mod physical;
mod segments;

pub(super) use crate::pipeline::execution::compile::{
    fuse_terminal_tensor_conversion, register_execution_kernels, select_terminal_normalize_layout,
};
pub(crate) use crate::pipeline::execution::physical::ImageExecutionGraph;
pub use crate::pipeline::execution::physical::ImageGraphInfo;
