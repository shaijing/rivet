//! CPU execution for registered operations.
pub(crate) mod linear;
pub(super) mod point;
mod spatial;
pub(super) mod stateful;
pub(super) mod structured;
pub(crate) mod typed;

use crate::backend::{KernelArgs, KernelDef, KernelExecutor, Operand};
use crate::{
    DType, Error, ExclusiveOperand, ExclusiveTensor, Generator, OpId, OpParams, OpResult,
    OutputSpec, Result, Storage, Tensor,
};

pub(crate) struct CpuKernel {
    pub(super) definition: &'static KernelDef,
    pub(super) execute: KernelFn,
}

fn native_input(tensor: &Tensor) -> super::CpuInput<'_> {
    match tensor.storage() {
        Storage::Cpu(storage) => super::CpuInput {
            storage,
            layout: tensor.layout(),
        },
    }
}

fn native_output((storage, shape): super::CpuOutput) -> Result<Tensor> {
    Tensor::from_exact_owned_storage(Storage::Cpu(storage), shape)
}

pub(super) type StorageResult = Result<(Storage, Option<Storage>)>;
type PointKernelFn = fn(OpId, &[Operand<'_>], &OpParams) -> StorageResult;
type AxisKernelFn = fn(OpId, &[Operand<'_>], usize) -> StorageResult;
type ReductionKernelFn =
    fn(OpId, &[Operand<'_>], &crate::tensor::ops::infer::ReductionPlan) -> StorageResult;
type StructuredKernelFn = fn(&[&Tensor], &OpParams, &OutputSpec) -> Result<OpResult>;
type FactoryKernelFn = fn(&[&Tensor], &OpParams, Option<&mut Generator>) -> Result<Tensor>;
type ExclusiveKernelFn = fn(&mut ExclusiveTensor, ExclusiveOperand<'_>, &OpParams) -> Result<()>;
type JoinKernelFn = fn(&[&Tensor], crate::Shape, usize) -> Result<Tensor>;

#[derive(Clone, Copy)]
pub(super) enum KernelFn {
    Typed,
    Point(PointKernelFn),
    Axis(AxisKernelFn),
    Reduction(ReductionKernelFn),
    Structured(StructuredKernelFn),
    Factory(FactoryKernelFn),
    Exclusive(ExclusiveKernelFn),
    Join(JoinKernelFn),
}

impl KernelFn {
    pub(super) const fn signature(self) -> crate::KernelSignature {
        use crate::KernelSignature as S;

        match self {
            Self::Point(_) => S::Point,
            Self::Axis(_) => S::Axis,
            Self::Reduction(_) => S::Reduction,
            Self::Structured(_) => S::Structured,
            Self::Factory(_) => S::Factory,
            Self::Exclusive(_) => S::Exclusive,
            Self::Join(_) => S::Join,
            Self::Typed => S::Typed,
        }
    }
}

impl CpuKernel {
    fn invalid(&self) -> Error {
        Error::UnsupportedBackendOperation {
            op: self.definition.id.name(),
        }
    }
}

impl KernelExecutor for CpuKernel {
    fn supports(&self, dtype: DType) -> bool {
        self.definition.supports(dtype)
    }
    fn dispatch_structured(
        &self,
        inputs: &[&Tensor],
        params: &OpParams,
        expected: &OutputSpec,
    ) -> Result<OpResult> {
        if let KernelFn::Structured(run) = self.execute {
            return run(inputs, params, expected);
        }
        Err(self.invalid())
    }
    fn dispatch_factory(
        &self,
        inputs: &[&Tensor],
        params: &OpParams,
        stream: Option<&mut Generator>,
    ) -> Result<Tensor> {
        if let KernelFn::Factory(run) = self.execute {
            return run(inputs, params, stream);
        }
        Err(self.invalid())
    }
    fn dispatch_exclusive(
        &self,
        x: &mut ExclusiveTensor,
        other: ExclusiveOperand<'_>,
        params: &OpParams,
    ) -> Result<()> {
        if let KernelFn::Exclusive(run) = self.execute {
            return run(x, other, params);
        }
        Err(self.invalid())
    }
    fn dispatch(
        &self,
        operands: &[Operand<'_>],
        args: KernelArgs<'_>,
    ) -> Result<(Storage, Option<Storage>)> {
        let id = self.definition.id;
        match (self.execute, args) {
            (KernelFn::Point(run), KernelArgs::Point(params)) => run(id, operands, params),
            (KernelFn::Axis(run), KernelArgs::Axis(axis)) => run(id, operands, axis),
            (KernelFn::Reduction(run), KernelArgs::Reduce(plan)) => run(id, operands, plan),
            _ => Err(self.invalid()),
        }
    }

    fn dispatch_join(
        &self,
        inputs: &[&Tensor],
        shape: crate::Shape,
        axis: usize,
    ) -> Result<Tensor> {
        let KernelFn::Join(run) = self.execute else {
            return Err(self.invalid());
        };
        if !self.supports(inputs[0].dtype()) {
            return Err(Error::UnsupportedDTypeForOp {
                op: self.definition.id.name(),
                dtype: inputs[0].dtype(),
            });
        }
        run(inputs, shape, axis)
    }
}

pub(super) fn join(inputs: &[&Tensor], shape: crate::Shape, axis: usize) -> Result<Tensor> {
    let first = native_input(inputs[0]);
    let operands = inputs.iter().map(|x| native_input(x));
    let output = first.storage.join(operands, &shape, axis)?;
    native_output((output, shape))
}
