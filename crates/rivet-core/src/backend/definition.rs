use crate::{DType, OpId};

/// A backend implementation and the primary data types it accepts.
/// Shape, layout and auxiliary argument checks belong to the operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelDef {
    pub id: OpId,
    pub dtypes: &'static [DType],
    pub(crate) dispatch: super::KernelDispatch,
}

impl KernelDef {
    /// Register an operation that owns its typed storage call.
    pub const fn new(id: OpId, dtypes: &'static [DType]) -> Self {
        Self {
            id,
            dtypes,
            dispatch: super::KernelDispatch::Typed,
        }
    }

    pub fn supports(&self, dtype: DType) -> bool {
        self.dtypes.contains(&dtype)
    }
}
