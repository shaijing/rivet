//! Fused optimizer updates on the input tensor stream.

use cuda_core::LaunchConfig;

use super::{Buffer, CudaStorage, launch::Params, storage::View};
use crate::{DType, Error, Layout, Result, backend::BackendStorage};

/// Coefficients for the fused SGD kernel.
#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct CudaSgdOptions {
    pub lr: f64,
    pub momentum: f64,
    pub dampening: f64,
    pub weight_decay: f64,
    pub nesterov: bool,
}

impl CudaStorage {
    pub(crate) fn sgd_update(
        &self,
        layout: &Layout,
        gradient: (&Self, &Layout),
        previous: Option<(&Self, &Layout)>,
        options: CudaSgdOptions,
    ) -> Result<(Self, Option<Self>)> {
        let dtype = self.dtype();
        if !matches!(dtype, DType::F32 | DType::F64) {
            return Err(Error::UnsupportedDTypeForOp {
                op: "cuda_sgd_update",
                dtype,
            });
        }
        for (input, view) in std::iter::once(gradient).chain(previous) {
            if input.dtype() != dtype {
                return Err(Error::DTypeMismatch {
                    lhs: dtype,
                    rhs: input.dtype(),
                });
            }
            if view.shape() != layout.shape() {
                return Err(Error::ShapeMismatchBinary {
                    lhs: layout.dims().to_vec(),
                    rhs: view.dims().to_vec(),
                });
            }
        }

        let device = self.device();
        let count = layout.checked_elem_count()?;
        let parameter_view = View::checked(self.len(), layout)?;
        let mut copied_gradient = None;
        let (gradient, gradient_view) =
            gradient
                .0
                .operand(gradient.1, device, &mut copied_gradient)?;
        let mut copied_previous = None;
        let previous = previous
            .map(|(buffer, view)| buffer.operand(view, device, &mut copied_previous))
            .transpose()?;
        // SAFETY: the fused kernel initializes each output element once.
        let output = unsafe { Buffer::for_full_write(device, count, dtype)? };
        let next = if options.momentum != 0.0 {
            // SAFETY: a non-null momentum output is initialized by the same kernel.
            Some(unsafe { Buffer::for_full_write(device, count, dtype)? })
        } else {
            None
        };
        if count != 0 {
            let kernel = device.kernel("sgd_update", dtype)?;
            let output_ptr = output.ptr();
            let next_ptr = next.as_ref().map_or(0, Buffer::ptr);
            let param_ptr = self.allocation.data.ptr();
            let grad_ptr = gradient.ptr();
            let (previous_ptr, previous_view) = previous
                .map(|(buffer, view)| (buffer.ptr(), view))
                .unwrap_or_default();
            let len = count as u64;
            let gradient_scale = 1.0 - options.dampening;
            let nesterov = u32::from(options.nesterov);
            let mut args = Params::default();
            args.arg(&output_ptr)
                .arg(&next_ptr)
                .arg(&param_ptr)
                .arg(&grad_ptr)
                .arg(&previous_ptr)
                .arg(&parameter_view)
                .arg(&gradient_view)
                .arg(&previous_view)
                .arg(&len)
                .arg(&options.lr)
                .arg(&options.momentum)
                .arg(&gradient_scale)
                .arg(&options.weight_decay)
                .arg(&nesterov);
            // SAFETY: validated layouts bound each input read. Operands are on
            // this stream, and the optional outputs use the kernel's null ABI.
            unsafe {
                args.launch(
                    device,
                    &kernel,
                    LaunchConfig {
                        grid_dim: (count.div_ceil(256).min(65535) as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    },
                )
            }?;
        }
        let wrap = |buffer| {
            device
                .wrap(layout.shape().clone(), buffer)
                .map(Self::from_buffer)
        };
        Ok((wrap(output)?, next.map(wrap).transpose()?))
    }
}
