//! Shared execution signatures. Backends own their function bindings.
use crate::tensor::ops::infer::ReductionPlan;
use crate::{
    DType, ExclusiveOperand, ExclusiveTensor, Generator, Layout, OpParams, OpResult, OutputSpec,
    Result, Shape, Storage, Tensor,
};

pub(crate) type Operand<'a> = (&'a Storage, &'a Layout);

/// A resolved implementation for one operation on the selected device.
pub(crate) trait KernelExecutor {
    fn supports(&self, dtype: DType) -> bool;
    fn dispatch_point(&self, operands: &[Operand<'_>], params: &OpParams) -> Result<Storage>;
    fn dispatch_axis(
        &self,
        operands: &[Operand<'_>],
        axis: usize,
    ) -> Result<(Storage, Option<Storage>)>;
    fn dispatch_reduction(
        &self,
        input: Operand<'_>,
        plan: &ReductionPlan,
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
