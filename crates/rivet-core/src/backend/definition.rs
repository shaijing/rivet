use crate::{DType, OpId};

/// Calling convention used by a backend kernel. Typed kernels use dedicated methods.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelSignature {
    Typed,
    Point,
    Axis,
    Reduction,
    Structured,
    Factory,
    Exclusive,
    Join,
}

impl KernelSignature {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Typed => "typed",
            Self::Point => "point",
            Self::Axis => "axis",
            Self::Reduction => "reduction",
            Self::Structured => "structured",
            Self::Factory => "factory",
            Self::Exclusive => "exclusive",
            Self::Join => "join",
        }
    }
}

/// Backend-neutral capability metadata for one registered kernel.
/// Shape, layout and auxiliary argument checks belong to the operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelDef {
    pub signature: KernelSignature,
    /// Whether the registration points directly to an implementation.
    pub function_bound: bool,
    pub id: OpId,
    pub dtypes: &'static [DType],
}

impl KernelDef {
    /// Describe support for an operation on a backend.
    pub const fn new(id: OpId, dtypes: &'static [DType]) -> Self {
        Self {
            id,
            dtypes,
            signature: KernelSignature::Typed,
            function_bound: false,
        }
    }

    pub fn supports(&self, dtype: DType) -> bool {
        self.dtypes.contains(&dtype)
    }
}
