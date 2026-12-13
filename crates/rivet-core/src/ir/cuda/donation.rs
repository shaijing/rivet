//! Only a single elementwise stage may overwrite an explicitly donated
//! contiguous device input. Never rebind another owner's buffer.
use super::{CudaProgram, CudaTensor, Primitive, Step, launch};
use crate::{Error, Result, autograd::mode};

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
        if let ([op], [Step::Launch(kernel, None)]) =
            (p.body.steps.as_slice(), self.0.steps.as_slice())
            && p.body.outputs == [p.body.inputs.len()]
            && op.args.contains(&donor)
            && op.spec == p.body.inputs[donor]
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
                // Copies fence their reads back to the owning stream before
                // releasing their borrow. All program arguments use that stream.
                let ptr = buffer.program_ptr()?;
                let mut pointers = Vec::with_capacity(op.args.len() + 1);
                pointers.push(ptr);
                for &slot in &op.args {
                    pointers.push(if slot == donor {
                        ptr
                    } else if slot < donor {
                        before[slot].buffer().program_ptr()?
                    } else {
                        after[slot - donor - 1].buffer().program_ptr()?
                    });
                }
                // SAFETY: the only output matches the exclusive donor in
                // dtype and extent. This whitelist has no inter-thread reads
                // of the donor: each thread loads only its own position, then
                // stores once. The generated parameters have no restrict
                // qualifier. All other buffers are distinct, live and checked.
                unsafe { launch::launch_pointers(self.device(), kernel, n, &pointers) }?;
                return Ok((vec![values.swap_remove(donor)], true));
            }
        }
        Ok((self.run(&values)?, false))
    }
}
