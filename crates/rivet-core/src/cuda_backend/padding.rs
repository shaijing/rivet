//! Constant padding on the owning CUDA stream.

use super::{
    Buffer, checked_len,
    launch::Params,
    storage::{CudaStorage, View},
};
use crate::{CpuStorageRef, Layout, Result, Shape, WithDType, backend::BackendStorage};
use cuda_core::{DeviceCopy, LaunchConfig};

#[repr(C)]
#[derive(Clone, Copy)]
struct Padding {
    dims: [u64; 32],
    before: [u64; 32],
}
// SAFETY: ABI matches the kernel parameter, with initialized fixed-width fields.
unsafe impl DeviceCopy for Padding {}

impl CudaStorage {
    pub(crate) fn pad_constant<T: WithDType>(
        &self,
        layout: &Layout,
        shape: &Shape,
        widths: &[(usize, usize)],
        value: T,
    ) -> Result<Self> {
        // Preserve typed integer and half bits without converting through f64.
        let value = T::into_cpu_storage_iter(std::iter::once(value))?;
        let bits = match value.as_ref() {
            CpuStorageRef::U8(x) => u64::from(x[0]),
            CpuStorageRef::U32(x) => u64::from(x[0]),
            CpuStorageRef::I16(x) => x[0] as u64,
            CpuStorageRef::I32(x) => x[0] as u64,
            CpuStorageRef::I64(x) => x[0] as u64,
            CpuStorageRef::F16(x) => u64::from(x[0].to_bits()),
            CpuStorageRef::BF16(x) => u64::from(x[0].to_bits()),
            CpuStorageRef::F32(x) => u64::from(x[0].to_bits()),
            CpuStorageRef::F64(x) => x[0].to_bits(),
        };
        self.pad_bits(layout, shape, widths, bits)
    }

    pub(crate) fn pad_bits(
        &self,
        layout: &Layout,
        shape: &Shape,
        widths: &[(usize, usize)],
        bits: u64,
    ) -> Result<Self> {
        let device = self.device();
        let n = checked_len(shape, self.dtype())?;
        if n == 0 {
            return device.zeros(shape, self.dtype()).map(Self::from_buffer);
        }
        let view = View::checked_with_axes(self.len(), layout, true)?;
        let mut params = Padding {
            dims: [0; 32],
            before: [0; 32],
        };
        for (axis, (&size, &(before, _))) in shape.dims().iter().zip(widths).enumerate() {
            params.dims[axis] = size as u64;
            params.before[axis] = before as u64;
        }
        // SAFETY: the kernel writes every element before the buffer is exposed.
        let output = unsafe { Buffer::for_full_write(device, n, self.dtype())? };
        let output_ptr = output.ptr();
        let input_ptr = self.allocation.data.ptr();
        let count = n as u64;
        let function = device.kernel("pad_constant", self.dtype())?;
        let mut launch = Params::default();
        launch
            .arg(&output_ptr)
            .arg(&input_ptr)
            .arg(&view)
            .arg(&params)
            .arg(&count)
            .arg(&bits);
        // SAFETY: Tensor::pad_impl validates the full padded shape. Only
        // original coordinates inside the checked source view are loaded.
        unsafe {
            launch.launch(
                device,
                &function,
                LaunchConfig {
                    grid_dim: (n.div_ceil(256).min(65535) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
            )?
        };
        device.wrap(shape.clone(), output).map(Self::from_buffer)
    }
}
