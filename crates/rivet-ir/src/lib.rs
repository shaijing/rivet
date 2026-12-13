//! Task-local tensor IR. No device, tensor storage or autograd dependencies.
//! Build a function, verify it and lower to a context-independent slot plan.
mod dialect;
mod function;
pub mod linear;
mod plan;
mod regions;

pub use dialect::{IndexData, IndexMap, Op};
pub use function::{Builder, Function};
pub use plan::{
    BoundStep, ExecutionPlan, FrozenBlock, FrozenOp, OpId, Producer, Step, ValueId, ValueInfo,
};
pub use regions::{LoopInfo, RegionKind};

#[derive(Debug, thiserror::Error)]
#[error("Pliron: {0}")]
pub struct IrError(pub String);

type Result<T> = std::result::Result<T, IrError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Element {
    F32,
    F64,
}

/// Logical type independent of placement and storage.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TensorType {
    pub element: Element,
    pub dims: Vec<usize>,
}
