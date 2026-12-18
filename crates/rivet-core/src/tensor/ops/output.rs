//! Validate typed kernel results against the inferred output.
use super::{OpId, OpOutput, OpParams, OutputSpec, Primitive};
use crate::{Error, Result, Tensor};

pub(crate) trait CheckedOutput {
    fn matches(&self, spec: &OutputSpec) -> bool;
}

fn matches_tensor(spec: &OutputSpec, i: usize, t: &Tensor) -> bool {
    spec.tensors.get(i).is_some_and(|s| {
        s.dtype == t.dtype()
            && &s.device == t.device()
            && s.shape.len() == t.rank()
            && s.shape
                .iter()
                .zip(t.dims())
                .all(|(a, &b)| a.is_none_or(|n| n == b))
    })
}

impl CheckedOutput for Tensor {
    fn matches(&self, spec: &OutputSpec) -> bool {
        spec.output == OpOutput::Tensor && matches_tensor(spec, 0, self)
    }
}
impl CheckedOutput for (Tensor, Tensor) {
    fn matches(&self, spec: &OutputSpec) -> bool {
        spec.output == OpOutput::Pair
            && matches_tensor(spec, 0, &self.0)
            && matches_tensor(spec, 1, &self.1)
    }
}
impl CheckedOutput for (Tensor, Tensor, Tensor) {
    fn matches(&self, spec: &OutputSpec) -> bool {
        spec.output == OpOutput::Triple
            && matches_tensor(spec, 0, &self.0)
            && matches_tensor(spec, 1, &self.1)
            && matches_tensor(spec, 2, &self.2)
    }
}
impl CheckedOutput for Vec<Tensor> {
    fn matches(&self, spec: &OutputSpec) -> bool {
        spec.output == OpOutput::List
            && spec.tensors.len() == self.len()
            && self
                .iter()
                .enumerate()
                .all(|(i, t)| matches_tensor(spec, i, t))
    }
}
impl CheckedOutput for bool {
    fn matches(&self, spec: &OutputSpec) -> bool {
        spec.output == OpOutput::Bool
    }
}
impl CheckedOutput for usize {
    fn matches(&self, spec: &OutputSpec) -> bool {
        spec.output == OpOutput::Index
    }
}
pub(super) fn invalid_params(id: OpId) -> Error {
    Error::InvalidArgument {
        op: id.name(),
        reason: "incompatible operation parameters",
    }
}

impl Primitive {
    fn invalid(&self, reason: &'static str) -> Error {
        Error::InvalidArgument {
            op: self.name,
            reason,
        }
    }

    pub(super) fn checked_output<R: CheckedOutput>(
        &self,
        inputs: &[&Tensor],
        params: &OpParams,
        run: impl FnOnce(&OutputSpec) -> Result<R>,
    ) -> Result<R> {
        let specs: Vec<_> = inputs.iter().map(|t| t.spec().clone()).collect();
        let expected = self.infer_registered(&specs, &params.infer_options())?;
        let result = run(&expected)?;
        if !result.matches(&expected) {
            return Err(self.invalid("execution result disagrees with inferred output"));
        }
        Ok(result)
    }
}
