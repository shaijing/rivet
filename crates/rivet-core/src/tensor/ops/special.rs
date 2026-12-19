//! Validation and typed writes for exclusive tensor mutations.

use crate::tensor::ops::OpParams;
use crate::{ExclusiveTensor, OpId, Result, Tensor};

pub(crate) trait Mutation {
    const ID: OpId;
    fn apply<'a>(
        dst: &'a mut ExclusiveTensor,
        other: Self::Other<'a>,
        params: &OpParams,
    ) -> Result<()>;
    type Other<'a>: MutationInputs;
}

pub(crate) trait MutationInputs {
    fn validate(&self, dest: &ExclusiveTensor, id: OpId, params: &OpParams) -> Result<()>;
}

impl MutationInputs for [&Tensor; 0] {
    fn validate(&self, dest: &ExclusiveTensor, id: OpId, params: &OpParams) -> Result<()> {
        id.infer(std::slice::from_ref(dest.spec()), &params.infer_options())?;
        Ok(())
    }
}

impl MutationInputs for [&Tensor; 1] {
    fn validate(&self, dest: &ExclusiveTensor, id: OpId, params: &OpParams) -> Result<()> {
        id.infer(
            &[dest.spec().clone(), self[0].spec().clone()],
            &params.infer_options(),
        )?;
        Ok(())
    }
}

impl MutationInputs for [&Tensor; 2] {
    fn validate(&self, dest: &ExclusiveTensor, id: OpId, params: &OpParams) -> Result<()> {
        id.infer(
            &[
                dest.spec().clone(),
                self[0].spec().clone(),
                self[1].spec().clone(),
            ],
            &params.infer_options(),
        )?;
        Ok(())
    }
}

impl MutationInputs for &mut ExclusiveTensor {
    fn validate(&self, dest: &ExclusiveTensor, id: OpId, params: &OpParams) -> Result<()> {
        id.infer(
            &[dest.spec().clone(), self.spec().clone()],
            &params.infer_options(),
        )?;
        Ok(())
    }
}

impl ExclusiveTensor {
    pub(super) fn update<'a, Op: Mutation>(
        &'a mut self,
        other: Op::Other<'a>,
        params: &'a OpParams,
    ) -> Result<()> {
        other.validate(self, Op::ID, params)?;
        if !self.device().supports(Op::ID, self.dtype()) {
            return Err(crate::Error::UnsupportedBackendOperation { op: Op::ID.name() });
        }
        Op::apply(self, other, params)
    }
}

macro_rules! declare {
    (@output Bool) => { bool };
    (@output Index) => { usize };
    (@output Tensor) => { $crate::Tensor };
    (@output Pair) => { ($crate::Tensor, $crate::Tensor) };
    (@output Triple) => { ($crate::Tensor, $crate::Tensor, $crate::Tensor) };
    (@output List) => { Vec<$crate::Tensor> };
}
pub(crate) use declare;
