use crate::{DType, OpId};

/// Backend-neutral capability metadata for one registered kernel.
/// Shape, layout and auxiliary argument checks belong to the operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelDef {
    pub id: OpId,
    pub dtypes: &'static [DType],
}

impl KernelDef {
    /// Describe support for an operation on a backend.
    pub const fn new(id: OpId, dtypes: &'static [DType]) -> Self {
        Self { id, dtypes }
    }

    pub fn supports(&self, dtype: DType) -> bool {
        self.dtypes.contains(&dtype)
    }
}
