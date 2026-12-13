//! CUDA indexing and view remapping.

use super::storage::{CudaStorage, Kernel};
use crate::{Error, Layout, Result, backend::BackendStorage};

impl CudaStorage {
    pub(crate) fn flip(&self, layout: &Layout, axes: &[usize]) -> Result<Self> {
        let dims = layout.dims();
        let mut reverse = 0u32;
        for &axis in axes {
            let size = dims.get(axis).ok_or(Error::InvalidDim {
                dim: axis,
                rank: dims.len(),
            })?;
            if *size > 1 {
                let bit = u32::try_from(axis)
                    .ok()
                    .and_then(|axis| 1u32.checked_shl(axis))
                    .ok_or(Error::UnsupportedBackendOperation {
                        op: "CUDA flip rank > 32",
                    })?;
                // Repeating an axis reverses it twice, as on the CPU.
                reverse ^= bit;
            }
        }
        let count = layout.checked_elem_count()?;
        if reverse == 0 || count == 0 {
            return self.copy_to(layout, self.device());
        }
        self.launch(layout, self.dtype(), count, Kernel::Flip(reverse))
    }
}
