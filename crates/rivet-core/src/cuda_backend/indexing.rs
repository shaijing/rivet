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

impl CudaStorage {
    pub(crate) fn indexed(
        &self,
        layout: &Layout,
        (ids, ids_layout): (&Self, &Layout),
        source: Option<(&Self, &Layout)>,
        dim: usize,
        op: &'static str,
    ) -> Result<Self> {
        use super::{launch::Params, storage::View};
        use crate::{DType, Shape};
        use cuda_core::LaunchConfig;

        let device = self.device();
        let dtype = self.dtype();
        if !matches!(dtype, DType::F32 | DType::F64) || !ids.dtype().is_int() {
            return Err(Error::UnsupportedDTypeForOp {
                op,
                dtype: if ids.dtype().is_int() {
                    dtype
                } else {
                    ids.dtype()
                },
            });
        }
        let select = matches!(op, "index_select" | "index_add");
        let mut dims = layout.dims().to_vec();
        let size = dims[dim];
        let selected = if select {
            dims[dim] = ids_layout.dims()[0];
            Shape::from(dims)
        } else {
            ids_layout.shape().clone()
        };
        let count = selected.checked_elem_count()?;
        let result = if source.is_some() {
            self.copy_to(layout, device)?
        } else {
            Self::from_buffer(device.zeros(&selected, dtype)?)
        };
        if count == 0 {
            return Ok(result);
        }
        let full_layout = if source.is_some() {
            Layout::contiguous(layout.shape())
        } else {
            layout.clone()
        };
        let mut active = selected.dims().to_vec();
        active[dim] = size;
        let active = Layout::new(
            active.into(),
            full_layout.stride().to_vec(),
            full_layout.start_offset(),
        )?;
        let full = if source.is_some() { &result } else { self };
        let view = View::checked_with_axes(full.len(), &active, true)?;
        let ids = ids.dense(ids_layout, device)?;
        let ids = if ids.dtype() == DType::I64 {
            ids
        } else {
            let shape = ids.shape().clone();
            Self::from_buffer(ids)
                .to_dtype(&Layout::contiguous(&shape), DType::I64)?
                .raw(shape)
        };
        let update = source.map(|(src, l)| src.dense(l, device)).transpose()?;
        let selected_ptr = update
            .as_ref()
            .map_or_else(|| result.allocation.data.ptr(), |s| s.buffer().ptr());
        let full_ptr = full.allocation.data.ptr();
        let ids_ptr = ids.buffer().ptr();
        let invalid = device.zeros(2, DType::I64)?;
        let invalid_ptr = invalid.buffer().ptr();
        let width = selected.dims()[dim] as u64;
        let lanes = count as u64 / width;
        let inner = selected.dims()[dim + 1..].iter().product::<usize>() as u64;
        let axis = dim as u32;
        let shared = u32::from(select);
        let mode = match op {
            "scatter" => 2u32,
            "index_add" | "scatter_add" => 1,
            _ => 0,
        };
        let f = device.kernel("indexed", dtype)?;
        let mut launch = Params::default();
        launch
            .arg(&full_ptr)
            .arg(&selected_ptr)
            .arg(&ids_ptr)
            .arg(&invalid_ptr)
            .arg(&view)
            .arg(&lanes)
            .arg(&width)
            .arg(&inner)
            .arg(&axis)
            .arg(&shared)
            .arg(&mode);
        // SAFETY: validated public shapes and disjoint update lanes bound
        // the selected buffer. The kernel checks each id before dereferencing.
        unsafe {
            launch.launch(
                device,
                &f,
                LaunchConfig {
                    grid_dim: (lanes.div_ceil(256).min(65535) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
            )?;
        }
        // Return synchronous index errors without downloading the index array.
        let status = invalid.to_cpu()?.to_vec::<i64>()?;
        if status[0] != 0 {
            let value = status[1];
            let index = usize::try_from(value).map_err(|_| Error::NegativeIndex { op, value })?;
            return Err(Error::InvalidIndex { op, index, size });
        }
        Ok(result)
    }
}
