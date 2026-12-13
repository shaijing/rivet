//! Masked selection on CUDA.

use super::storage::{CudaStorage, Kernel};
use crate::{DType, Error, Layout, Result, backend::BackendStorage};

impl CudaStorage {
    pub(crate) fn select(
        &self,
        l: &Layout,
        rhs: &Self,
        right: &Layout,
        mask: &Self,
        condition: &Layout,
    ) -> Result<Self> {
        if mask.dtype() != DType::U8
            || rhs.dtype() != self.dtype()
            || l.dims() != right.dims()
            || l.dims() != condition.dims()
        {
            return Err(Error::UnsupportedBackendOperation { op: "where_cond" });
        }
        self.launch(
            l,
            self.dtype(),
            l.checked_elem_count()?,
            Kernel::Select {
                rhs,
                right,
                mask,
                condition,
            },
        )
    }
}
