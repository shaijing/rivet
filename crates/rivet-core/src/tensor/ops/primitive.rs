//! Logical calls bind typed operands before device selection.

use crate::Result;
use crate::tensor::ops::{OpFamily, OpId, OpKind, OpSchema};

/// How an eager primitive treats its non-tensor parameter payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ParamKind {
    Static,
    Dynamic,
    Mixed,
}

impl ParamKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Static => "static",
            Self::Dynamic => "dynamic",
            Self::Mixed => "mixed",
        }
    }
}

/// Operand normalization before PJRT specialization. Literal parameters
/// already inside a traced function stay constants for XLA folding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ParamRule {
    Static,
    Dynamic,
    Mixed,
    Right(OpId),
    Left(OpId),
}

impl ParamRule {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Left(_) => "left",
            Self::Right(_) => "right",
            _ => self.kind().name(),
        }
    }

    pub const fn kind(self) -> ParamKind {
        match self {
            Self::Static => ParamKind::Static,
            Self::Mixed => ParamKind::Mixed,
            _ => ParamKind::Dynamic,
        }
    }

    pub const fn tensor_op(self) -> Option<OpId> {
        match self {
            Self::Left(op) | Self::Right(op) => Some(op),
            _ => None,
        }
    }
}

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

#[derive(Clone, Copy, Debug)]
pub(crate) enum EagerDTypes {
    Cpu(&'static [crate::DType]),
    Shared(&'static [crate::DType]),
}

impl EagerDTypes {
    pub(crate) fn for_device(self, device: crate::Device) -> &'static [crate::DType] {
        match self {
            Self::Cpu(_) if !device.is_cpu() => &[],
            Self::Cpu(types) | Self::Shared(types) => types,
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
    pub param_rule: ParamRule,
    pub batch_kind: crate::BatchKind,
    pub jet_kind: JetKind,
    pub ir_kind: crate::IrKind,
    pub(crate) host_dtypes: &'static [crate::DType],
    pub(crate) eager_dtypes: Option<EagerDTypes>,
    pub lowering: Option<crate::LoweringRegistration>,
    pub(crate) ir: Option<crate::ir::Definition>,
    pub jvp_kind: JvpKind,
    pub schema: OpSchema,
    pub method: &'static str,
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
pub trait Eager<I, P>: PrimitiveId + Sized {
    type Output;
    /// Only non-compiled operations implement a direct body.
    fn eager(self, _inputs: I, _params: P) -> Result<Self::Output> {
        Err(crate::Error::UnsupportedBackendOperation {
            op: self.id().name(),
        })
    }
}

/// Single dispatch point for typed primitive calls.
#[inline]
pub fn bind<I, P, Op: PrimitiveOp<I, P>>(op: Op, inputs: I, params: P) -> Result<Op::Output> {
    op.dispatch(inputs, params)
}
