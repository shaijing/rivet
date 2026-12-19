//! Scalar arithmetic contracts shared by tensor operations and native kernels.
use super::{BinaryOp, CmpOp, UnaryOp};
use crate::Result;

pub trait BinaryElement: Copy + Send + Sync + 'static {
    fn apply(op: BinaryOp, lhs: Self, rhs: Self) -> Result<Self>;
}

pub trait CmpElement: Copy + Send + Sync + 'static {
    fn compare(op: CmpOp, lhs: Self, rhs: Self) -> u8;
}

pub trait UnaryElement: Copy + Send + Sync + 'static {
    fn apply(op: UnaryOp, value: Self) -> Self;
}

pub use rivet_kernels::ReduceElement;
pub(crate) use rivet_kernels::{Number, select_extreme};
