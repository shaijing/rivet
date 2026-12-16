//! Shared execution signatures. Backends own their dispatch selectors.
use crate::tensor::ops::infer::ReductionPlan;
use crate::{
    DType, ExclusiveOperand, ExclusiveTensor, Generator, Layout, OpParams, OpResult, OutputSpec,
    Result, Shape, Storage, Tensor,
};

pub(crate) enum KernelArgs<'a> {
    Point(&'a OpParams),
    Axis(usize),
    Reduce(&'a ReductionPlan),
}

pub(crate) type Operand<'a> = (&'a Storage, &'a Layout);

/// A resolved implementation for one operation on the selected device.
pub(crate) trait KernelExecutor {
    fn supports(&self, dtype: DType) -> bool;
    fn dispatch(
        &self,
        operands: &[Operand<'_>],
        args: KernelArgs<'_>,
    ) -> Result<(Storage, Option<Storage>)>;
    fn dispatch_join(&self, inputs: &[&Tensor], shape: Shape, axis: usize) -> Result<Tensor>;
    fn dispatch_structured(
        &self,
        inputs: &[&Tensor],
        params: &OpParams,
        expected: &OutputSpec,
    ) -> Result<OpResult>;
    fn dispatch_factory(
        &self,
        inputs: &[&Tensor],
        params: &OpParams,
        stream: Option<&mut Generator>,
    ) -> Result<Tensor>;
    fn dispatch_exclusive(
        &self,
        x: &mut ExclusiveTensor,
        other: ExclusiveOperand<'_>,
        params: &OpParams,
    ) -> Result<()>;
}
