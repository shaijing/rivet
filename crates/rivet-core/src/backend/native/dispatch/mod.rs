//! CPU execution for registered operations.
pub(crate) mod linear;
pub(crate) mod typed;

use crate::backend::{KernelDef, KernelExecutor, Operand};
use crate::tensor::ops::infer::ReductionPlan;
use crate::{
    CpuStorage, DType, Error, ExclusiveOperand, ExclusiveTensor, Generator, Layout, OpParams,
    OpResult, OutputSpec, Result, Storage, Tensor,
};

pub(crate) struct CpuKernel {
    pub(super) definition: &'static KernelDef,
    pub(super) execute: KernelFn,
}

pub(super) fn native_input(tensor: &Tensor) -> super::CpuInput<'_> {
    match tensor.storage() {
        Storage::Cpu(storage) => super::CpuInput {
            storage,
            layout: tensor.layout(),
        },
    }
}

pub(super) fn native_output((storage, shape): super::CpuOutput) -> Result<Tensor> {
    Tensor::from_exact_owned_storage(Storage::Cpu(storage), shape)
}

pub(super) type StorageResult = Result<(CpuStorage, Option<CpuStorage>)>;
type PointKernelFn = fn(&[Operand<'_>], &OpParams) -> Result<CpuStorage>;
type AxisKernelFn = fn(&[Operand<'_>], usize) -> StorageResult;
type ReductionKernelFn = fn(&CpuStorage, &Layout, &ReductionPlan) -> StorageResult;
type StructuredKernelFn = fn(&[&Tensor], &OpParams, &OutputSpec) -> Result<OpResult>;
type FactoryKernelFn = fn(&[&Tensor], &OpParams, Option<&mut Generator>) -> Result<Tensor>;
type ExclusiveKernelFn = fn(&mut ExclusiveTensor, ExclusiveOperand<'_>, &OpParams) -> Result<()>;
type JoinKernelFn = fn(&[&Tensor], crate::Shape, usize) -> Result<Tensor>;

#[derive(Clone, Copy)]
pub(super) enum KernelFn {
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

fn wrap_storage((values, aux): (CpuStorage, Option<CpuStorage>)) -> (Storage, Option<Storage>) {
    (Storage::Cpu(values), aux.map(Storage::Cpu))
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
    fn dispatch_point(&self, operands: &[Operand<'_>], params: &OpParams) -> Result<Storage> {
        let KernelFn::Point(run) = self.execute else {
            return Err(self.invalid());
        };
        run(operands, params).map(Storage::Cpu)
    }

    fn dispatch_axis(
        &self,
        operands: &[Operand<'_>],
        axis: usize,
    ) -> Result<(Storage, Option<Storage>)> {
        let KernelFn::Axis(run) = self.execute else {
            return Err(self.invalid());
        };
        run(operands, axis).map(wrap_storage)
    }

    fn dispatch_reduction(
        &self,
        (Storage::Cpu(x), layout): Operand<'_>,
        plan: &ReductionPlan,
    ) -> Result<(Storage, Option<Storage>)> {
        let KernelFn::Reduction(run) = self.execute else {
            return Err(self.invalid());
        };
        run(x, layout, plan).map(wrap_storage)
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
        let first = inputs.first().ok_or(Error::EmptyTensorList)?;
        if !self.supports(first.dtype()) {
            return Err(Error::UnsupportedDTypeForOp {
                op: self.definition.id.name(),
                dtype: first.dtype(),
            });
        }
        run(inputs, shape, axis)
    }
}
