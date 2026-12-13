//! A donation is authorized for the exact compiled schedule, never merely
//! by equal byte counts. Only this module can create a native reuse request.
use super::{CompiledProgram, KernelSource, Primitive, Program};
use crate::{Error, ExclusiveTensor, Result, Tensor, autograd};

pub(in crate::ir) struct Donation {
    index: usize,
    tensor: ExclusiveTensor,
}

impl Donation {
    pub(in crate::ir) fn into_parts(self) -> (usize, ExclusiveTensor) {
        (self.index, self.tensor)
    }
}

// The scalar emitter computes a complete RHS before storing output[i].
// A donor with the output shape can only be read at i throughout this
// expression. No other output, memcpy (including identity copies), scratch
// stage, permutation or contraction can read an overwritten element.
pub(super) fn pointwise(p: &Program, code: &KernelSource) -> bool {
    use Primitive::*;
    let [root] = p.body.outputs.as_slice() else {
        return false;
    };
    if *root < p.body.inputs.len() || code.loops != 1 || code.scratch_bytes != 0 {
        return false;
    }
    if p.spec(*root).dtype.is_int() {
        return false;
    }
    let shape = &p.spec(*root).shape;
    p.body.steps.iter().all(|s| match s.op {
        Constant(_) | Scalar(..) => true,
        Add | Sub | Mul | Div | Pow | Neg | Sin | Cos | Exp | Log | Tanh | Sqrt | Sigmoid
        | Powf(_) | StopGradient => &s.spec.shape == shape,
        _ => false,
    })
}

impl CompiledProgram {
    /// Consume an input vector and offer one tensor leaf for the sole output.
    /// Returns (outputs, reused). Aliases, saved residuals, partial layouts,
    /// active differentiation scopes and non-pointwise kernels use fresh
    /// storage. Ownership is transferred even on failure.
    pub fn run_donated(
        &self,
        mut inputs: Vec<Tensor>,
        donor: usize,
    ) -> Result<(Vec<Tensor>, bool)> {
        self.check_inputs(&inputs)?;
        let candidate = inputs.get(donor).ok_or(Error::InvalidArgument {
            op: "run_donated",
            reason: "donor input index out of range",
        })?;
        if self.0.pointwise
            && self.0.signature.inputs()[donor] == self.0.outputs[0]
            && candidate.device().is_cpu()
            && candidate.is_contiguous()
            && candidate.layout().start_offset() == 0
            && candidate.elem_count() != 0
            && candidate.storage_len() == candidate.elem_count()
            && autograd::mode::active().id.is_eager()
            && !inputs.iter().any(Tensor::requires_grad)
        {
            autograd::checkpoint::check_capture(inputs.iter())?;
            match inputs.remove(donor).try_into_exclusive() {
                Ok(tensor) => {
                    let request = Donation {
                        index: donor,
                        tensor,
                    };
                    let result = self.execute_kernel(self.program(), &inputs, Some(request))?;
                    return Ok((result, true));
                }
                Err(value) => inputs.insert(donor, value),
            }
        }
        Ok((self.run_checked(&inputs)?, false))
    }
}
