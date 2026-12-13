//! cuFFT execution for ordinary device-backed tensors.

use super::{
    Buffer, checked_len,
    launch::Params,
    storage::{CudaStorage, View},
};
use crate::{
    FftNorm, Layout, Result, Shape,
    backend::{BackendDevice, BackendStorage},
    cpu_backend::spectral::{Domain, Mapping},
};
use cuda_core::LaunchConfig;

fn config(count: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (count.div_ceil(256).min(65535) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

impl CudaStorage {
    pub(crate) fn spectral_transform(
        &self,
        layout: &Layout,
        shape: &Shape,
        axis: usize,
        n: usize,
        map: &Mapping,
    ) -> Result<Self> {
        let device = self.device();
        let dtype = self.dtype();
        let len = checked_len(shape, dtype)?;
        let available = layout.dims()[axis];
        if len == 0 || available == 0 {
            return BackendDevice::zeros(device, shape, dtype);
        }
        let rank = layout.dims().len() - usize::from(map.input != Domain::Real);
        let inner = Shape::from(layout.dims()[axis + 1..rank].to_vec()).checked_elem_count()?;
        let mut packed_dims = layout.dims()[..rank].to_vec();
        packed_dims[axis] = n;
        packed_dims.push(2);
        let packed_shape = Shape::from(packed_dims);
        let packed_len = checked_len(&packed_shape, dtype)?;
        let view = View::checked(self.len(), layout)?;
        // SAFETY: the pack kernel fills both components of every sample
        // before cuFFT reads this allocation on the same stream.
        let mut packed = unsafe { Buffer::for_full_write(device, packed_len, dtype)? };
        let count = packed_len / 2;
        let packed_ptr = packed.ptr();
        let input_ptr = self.allocation.data.ptr();
        let count_arg = count as u64;
        let inner_arg = inner as u64;
        let available_arg = available as u64;
        let n_arg = n as u64;
        let input_domain = map.input as u32;
        let mut launch = Params::default();
        launch
            .arg(&packed_ptr)
            .arg(&input_ptr)
            .arg(&view)
            .arg(&count_arg)
            .arg(&inner_arg)
            .arg(&available_arg)
            .arg(&n_arg)
            .arg(&input_domain);
        let pack = device.kernel("fft_pack", dtype)?;
        // SAFETY: checked views and shape products bound the pack kernel.
        unsafe { launch.launch(device, &pack, config(count)) }?;

        let scale = match (map.norm, map.inverse) {
            (FftNorm::Ortho, _) => 1. / (n as f64).sqrt(),
            (FftNorm::Backward, true) | (FftNorm::Forward, false) => 1. / n as f64,
            _ => 1.,
        };
        device.fft_in_place(&mut packed, n, inner, map.inverse, scale)?;
        if map.output == Domain::Complex && shape == &packed_shape {
            return device.wrap(shape.clone(), packed).map(Self::from_buffer);
        }
        // SAFETY: unpack initializes all elements on this stream.
        let output = unsafe { Buffer::for_full_write(device, len, dtype)? };
        let count = if map.output == Domain::Real {
            len
        } else {
            len / 2
        };
        let width = shape.dims()[axis] as u64;
        let out_ptr = output.ptr();
        let count_arg = count as u64;
        let output_domain = map.output as u32;
        let unpack = device.kernel("fft_unpack", dtype)?;
        let mut launch = Params::default();
        launch
            .arg(&out_ptr)
            .arg(&packed_ptr)
            .arg(&count_arg)
            .arg(&inner_arg)
            .arg(&width)
            .arg(&n_arg)
            .arg(&output_domain);
        // SAFETY: each output lane addresses at most n packed samples,
        // and excess positions are filled by the unpack kernel.
        unsafe { launch.launch(device, &unpack, config(count)) }?;
        device.wrap(shape.clone(), output).map(Self::from_buffer)
    }
}
