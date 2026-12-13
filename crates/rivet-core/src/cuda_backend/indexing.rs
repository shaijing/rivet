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

/// Materialize concatenation or stack from disjoint slices of a fresh allocation.
pub(crate) fn join(
    inputs: &[(&crate::Storage, &Layout)],
    shape: &crate::Shape,
    dim: usize,
) -> Result<CudaStorage> {
    use super::{Buffer, checked_len, launch::Params, storage::View};
    use cuda_core::LaunchConfig;

    let Some((crate::Storage::Cuda(first), first_layout)) = inputs.first().copied() else {
        return Err(Error::DeviceMismatch);
    };
    let device = first.device();
    let dtype = first.dtype();
    let len = checked_len(shape, dtype)?;
    if len == 0 {
        return device.zeros(shape, dtype).map(CudaStorage::from_buffer);
    }
    let stack = first_layout.dims().len() < shape.rank();
    // SAFETY: every source is copied into a disjoint slice of the output.
    // The public shape checks guarantee those slices cover the allocation.
    let output = unsafe { Buffer::for_full_write(device, len, dtype)? };
    let destination = Layout::contiguous(shape.clone());
    let kernel = device.kernel("copy_into", dtype)?;
    let output_ptr = output.ptr();
    let mut offset = 0;
    for &(source, layout) in inputs {
        let crate::Storage::Cuda(source) = source else {
            return Err(Error::DeviceMismatch);
        };
        let width = if stack { 1 } else { layout.dims()[dim] };
        let dest = destination.narrow(dim, offset, width)?;
        offset += width;
        let count = layout.checked_elem_count()?;
        if count == 0 {
            continue;
        }
        let dest = if stack { dest.squeeze(dim)? } else { dest };
        let dest = View::checked(len, &dest)?;
        let mut staged = None;
        let (buffer, source) = source.operand(layout, device, &mut staged)?;
        let input_ptr = buffer.ptr();
        let count_arg = count as u64;
        let mut launch = Params::default();
        launch
            .arg(&output_ptr)
            .arg(&input_ptr)
            .arg(&source)
            .arg(&dest)
            .arg(&count_arg);
        // SAFETY: validated source and destination views bound every access.
        unsafe {
            launch.launch(
                device,
                &kernel,
                LaunchConfig {
                    grid_dim: (count.div_ceil(256).min(65535) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
            )?
        };
    }
    device
        .wrap(shape.clone(), output)
        .map(CudaStorage::from_buffer)
}
