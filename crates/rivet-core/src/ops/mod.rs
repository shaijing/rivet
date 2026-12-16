//! Shared operation identities, parameters and scalar contracts.
pub mod attributes;
pub mod element;
mod registry;
pub use registry::OpId;

/// Element-wise binary operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Minimum,
    Maximum,
}

/// Element-wise comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

/// Reduction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceOp {
    Sum,
    Min,
    Max,
    ArgMin,
    ArgMax,
}

/// Runtime unary operation selected by the small CPU kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Abs,
}

#[derive(Clone, Copy)]
pub(crate) enum ElementwiseOp {
    Exp,
    Log,
    Log1p,
    Expm1,
    Sqrt,
    Recip,
    Rsqrt,
    Floor,
    Ceil,
    Trunc,
    Sign,
    RoundTo(i32),
}

macro_rules! op_ids {
    ($kind:ident, $($variant:ident),+) => {
        impl From<$kind> for OpId {
            fn from(op: $kind) -> Self {
                match op { $($kind::$variant => Self::$variant,)+ }
            }
        }
    };
}

op_ids!(BinaryOp, Add, Sub, Mul, Div, Minimum, Maximum);
op_ids!(UnaryOp, Neg, Abs);
op_ids!(CmpOp, Eq, Ne, Lt, Le, Gt, Ge);
op_ids!(ReduceOp, Sum, Min, Max, ArgMin, ArgMax);

impl From<ElementwiseOp> for OpId {
    fn from(op: ElementwiseOp) -> Self {
        use ElementwiseOp::*;
        match op {
            Exp => Self::Exp,
            Log => Self::Log,
            Log1p => Self::Log1p,
            Expm1 => Self::Expm1,
            Sqrt => Self::Sqrt,
            Recip => Self::Recip,
            Rsqrt => Self::Rsqrt,
            Floor => Self::Floor,
            Ceil => Self::Ceil,
            Trunc => Self::Trunc,
            Sign => Self::Sign,
            RoundTo(_) => Self::RoundTo,
        }
    }
}

impl ElementwiseOp {
    pub(crate) fn name(self) -> &'static str {
        OpId::from(self).name()
    }
}
