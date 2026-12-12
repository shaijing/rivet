//! Only a single elementwise stage may overwrite an explicitly donated
//! contiguous device input. Never rebind another owner's buffer.
use super::{Buffer, CudaProgram, CudaTensor, Primitive, Step, cuda_error};
use crate::{Error, Result, autograd::mode};
use cudarc::driver::{DevicePtrMut, LaunchConfig, PushKernelArg};

impl CudaProgram {
    pub fn run_donated(
        &self,
        mut values: Vec<CudaTensor>,
        donor: usize,
    ) -> Result<(Vec<CudaTensor>, bool)> {
        self.check_inputs(&values)?;
        let input = values.get(donor).ok_or(Error::InvalidArgument {
            op: "cuda_run_donated",
            reason: "input position out of range",
        })?;
        let p = self.program();
        use Primitive::*;
        if let ([op], [Step::Launch(kernel, None)]) = (p.steps.as_slice(), self.0.steps.as_slice())
            && p.outputs == [p.inputs.len()]
            && op.args.contains(&donor)
            && op.spec == p.inputs[donor]
            && matches!(
                op.op,
                Add | Sub
                    | Mul
                    | Div
                    | Neg
                    | Exp
                    | Log
                    | Sin
                    | Cos
                    | Tanh
                    | Sigmoid
                    | Pow
                    | Powf(_)
                    | Sqrt
                    | Atan2
                    | Hypot
                    | StopGradient
            )
            && mode::active().id.is_eager()
            && !values.iter().any(CudaTensor::requires_grad)
            && input.elem_count() > 0
        {
            let n = input.elem_count();
            let (before, rest) = values.split_at_mut(donor);
            let (dst, after) = rest.split_first_mut().expect("checked donor index");
            if let Some(buffer) = dst.exclusive_buffer() {
                let stream = self.device().stream();
                self.device()
                    .context()
                    .bind_to_thread()
                    .map_err(cuda_error)?;
                // One exclusive borrow supplies both the input and output
                // pointer. The guard orders the write after pending reads
                // and records a completion event before ownership returns.
                let (ptr, guard) = match buffer {
                    Buffer::U8(_) | Buffer::I64(_) => {
                        return Err(Error::UnsupportedBackendOperation {
                            op: "CUDA program dtype",
                        });
                    }
                    Buffer::F32(t) => t.device_ptr_mut(stream),
                    Buffer::F64(t) => t.device_ptr_mut(stream),
                };
                let mut launch = stream.launch_builder(kernel);
                launch.arg(&ptr);
                for &slot in &op.args {
                    if slot == donor {
                        launch.arg(&ptr);
                        continue;
                    }
                    let x = if slot < donor {
                        &before[slot]
                    } else {
                        &after[slot - donor - 1]
                    };
                    match x.buffer() {
                        Buffer::U8(_) | Buffer::I64(_) => {
                            return Err(Error::UnsupportedBackendOperation {
                                op: "CUDA program dtype",
                            });
                        }
                        Buffer::F32(t) => launch.arg(t),
                        Buffer::F64(t) => launch.arg(t),
                    };
                }
                let config = LaunchConfig {
                    grid_dim: (n.div_ceil(256).min(65535) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                // SAFETY: the only output matches the exclusive donor in
                // dtype and extent. This whitelist has no inter-thread reads
                // of the donor: each thread loads only its own position, then
                // stores once. The generated parameters have no restrict
                // qualifier. All other buffers are distinct, live and checked.
                unsafe { launch.launch(config) }.map_err(cuda_error)?;
                drop(guard);
                self.device().count_kernel();
                return Ok((vec![values.swap_remove(donor)], true));
            }
        }
        Ok((self.run(&values)?, false))
    }
}
