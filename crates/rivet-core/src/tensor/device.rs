use crate::{DType, OpId, Result};

/// A physical PJRT device.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Device {
    #[default]
    Cpu,
    Cuda(usize),
}

impl Device {
    /// Query an operation without allocating tensor storage.
    pub fn op_info(&self, id: OpId) -> crate::OpInfo {
        crate::OpInfo {
            definition: id.primitive(),
            supported_dtypes: self.supported_dtypes(id),
        }
    }

    /// Iterate in registration order, optionally filtering by primary dtype.
    pub fn op_registry(&self, dtype: Option<DType>) -> impl Iterator<Item = crate::OpInfo> + '_ {
        crate::PRIMITIVES
            .iter()
            .filter(move |def| dtype.is_none_or(|t| self.supports(def.id, t)))
            .map(move |def| self.op_info(def.id))
    }

    pub fn lowering_target(self) -> crate::LoweringTarget {
        match self {
            Self::Cpu => crate::LoweringTarget::Cpu,
            Self::Cuda(_) => crate::LoweringTarget::Cuda,
        }
    }

    pub fn is_cpu(&self) -> bool {
        matches!(self, Self::Cpu)
    }
    pub fn same_device(&self, rhs: &Self) -> bool {
        self == rhs
    }

    /// All supported primary data types, including views and composites.
    pub fn supported_dtypes(&self, op: OpId) -> &'static [DType] {
        crate::backend::xla::supported_dtypes(op, *self)
    }

    /// Query support for a data dtype. Shapes and auxiliary inputs are
    /// validated separately when the operation runs.
    pub fn supports(&self, op: OpId, dtype: DType) -> bool {
        self.supported_dtypes(op).contains(&dtype)
    }

    /// Registered operations supported for the primary data dtype.
    pub fn supported_ops(&self, dtype: DType) -> impl Iterator<Item = OpId> + '_ {
        OpId::all()
            .iter()
            .copied()
            .filter(move |&op| self.supports(op, dtype))
    }

    /// Wait for outstanding work on the physical device.
    pub fn synchronize(&self) -> Result<()> {
        crate::backend::xla::synchronize(*self)
    }
}
