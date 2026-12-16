use crate::{DType, OpId};

/// A backend implementation and the primary data types it accepts.
/// Shape, layout and auxiliary argument checks belong to the operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelDef {
    pub id: OpId,
    pub dtypes: &'static [DType],
}

impl KernelDef {
    pub fn supports(&self, dtype: DType) -> bool {
        self.dtypes.contains(&dtype)
    }
}
