//! Logical calls bind typed operands before device selection.
use super::{OpFamily, OpId, OpKind, OpSchema};
use crate::Result;

/// Static differentiation strategy declared by a built-in primitive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum JvpKind {
    /// No tensor operands.
    Independent,
    /// The output is locally constant or discrete.
    Zero,
    Linear,
    Bilinear,
    /// Delegates to other differentiable tensor operations.
    Composite,
    /// A primitive-specific typed rule.
    Custom,
    /// Exclusive mutation cannot consume a traced value.
    NonDifferentiable,
}

impl JvpKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Independent => "independent",
            Self::Zero => "zero",
            Self::Linear => "linear",
            Self::Bilinear => "bilinear",
            Self::Composite => "composite",
            Self::Custom => "custom",
            Self::NonDifferentiable => "non_differentiable",
        }
    }
}

/// Static Taylor propagation strategy declared by a built-in primitive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum JetKind {
    /// No tensor operands.
    Independent,
    /// The output is locally constant or discrete.
    Zero,
    Linear,
    Bilinear,
    /// Delegates to other differentiable tensor operations.
    Composite,
    /// A primitive-specific typed rule.
    Recurrence,
    /// Exclusive mutation cannot consume a traced value.
    NonDifferentiable,
}

impl JetKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Independent => "independent",
            Self::Zero => "zero",
            Self::Linear => "linear",
            Self::Bilinear => "bilinear",
            Self::Composite => "composite",
            Self::Recurrence => "recurrence",
            Self::NonDifferentiable => "non_differentiable",
        }
    }
}

/// Backend-independent operation declared once by define_ops!.
#[derive(Clone, Copy, Debug)]
pub struct Primitive {
    pub id: OpId,
    pub name: &'static str,
    /// Alternate lookup keys sharing this definition.
    pub aliases: &'static [&'static str],
    pub family: OpFamily,
    pub kind: OpKind,
    pub jet_kind: JetKind,
    pub ir_kind: crate::IrKind,
    pub lowering: Option<crate::LoweringRegistration>,
    pub(crate) ir: Option<crate::ir::Definition>,
    pub jvp_kind: JvpKind,
    pub schema: OpSchema,
    pub method: &'static str,
    pub(crate) signature: Option<crate::KernelSignature>,
    pub(crate) infer_fn: super::infer::InferFn,
}

/// Identifies a logical operation independently of its argument representation.
pub trait PrimitiveId {
    fn id(&self) -> OpId;
}

/// A typed execution contract. Inputs and parameters retain their native
/// borrows, including mutable generators and exclusive destinations.
pub trait PrimitiveOp<I, P>: PrimitiveId {
    type Output;

    /// Eager implementation invoked by [`bind`].
    fn eager(self, inputs: I, params: P) -> Result<Self::Output>;

    /// Transform-aware entry used by bind. Custom operations default to eager.
    fn dispatch(self, inputs: I, params: P) -> Result<Self::Output>
    where
        Self: Sized,
    {
        self.eager(inputs, params)
    }
}

// Built-in implementations are private. The registry generates their public
// PrimitiveOp entry points so even direct eager calls validate traced inputs.
pub trait Eager<I, P>: PrimitiveId {
    type Output;
    fn eager(self, inputs: I, params: P) -> Result<Self::Output>;
}

/// Single dispatch point for typed primitive calls.
#[inline]
pub fn bind<I, P, Op: PrimitiveOp<I, P>>(op: Op, inputs: I, params: P) -> Result<Op::Output> {
    op.dispatch(inputs, params)
}

impl Primitive {
    /// Whether this operation declares a backend kernel.
    pub const fn uses_kernel_dispatch(&self) -> bool {
        self.signature.is_some()
    }

    pub(crate) const fn accepts_signature(&self, signature: crate::KernelSignature) -> bool {
        matches!(self.signature, Some(expected) if expected as usize == signature as usize)
    }
}
