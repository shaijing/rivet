//! Stable sorting by parallel merges of original positions.
use super::{CudaStorage, launch::Params, storage::View};
use crate::{DType, Error, Layout, Result, backend::BackendStorage};
use cuda_core::LaunchConfig;

impl CudaStorage {
    pub(crate) fn sorted_indices(
        &self,
        layout: &Layout,
        axis: usize,
        descending: bool,
    ) -> Result<Self> {
        if !matches!(self.dtype(), DType::F32 | DType::F64) {
            return Err(Error::UnsupportedDTypeForOp {
                op: "argsort",
                dtype: self.dtype(),
            });
        }
        let device = self.device();
        let count = layout.checked_elem_count()? as u64;
        let width = layout.dims()[axis] as u64;
        let mut src = device.zeros(layout.shape(), DType::I64)?;
        if width < 2 || count == 0 {
            return Ok(Self::from_buffer(src));
        }
        let mut dst = device.zeros(layout.shape(), DType::I64)?;
        let view = View::checked(self.len(), layout)?;
        let values = self.allocation.data.ptr();
        let inner = layout.dims()[axis + 1..].iter().product::<usize>() as u64;
        let descending = u32::from(descending);
        let f = device.kernel("merge", self.dtype())?;
        let mut span = 1u64;
        while span < width {
            let input = src.buffer().ptr();
            let output = dst.buffer().ptr();
            let mut launch = Params::default();
            launch
                .arg(&output)
                .arg(&input)
                .arg(&values)
                .arg(&view)
                .arg(&count)
                .arg(&width)
                .arg(&inner)
                .arg(&span)
                .arg(&descending);
            // SAFETY: both buffers cover every lane. The sorted halves
            // contain permutations of disjoint index ranges.
            unsafe {
                launch.launch(
                    device,
                    &f,
                    LaunchConfig {
                        grid_dim: (count.div_ceil(256).min(65535) as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    },
                )?;
            }
            std::mem::swap(&mut src, &mut dst);
            span *= 2;
        }
        Ok(Self::from_buffer(src))
    }
}
