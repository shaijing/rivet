//! CPU execution for registered operations.
pub(crate) mod linear;
mod spatial;
pub(super) mod stateful;
pub(super) mod structured;
pub(crate) mod typed;

use crate::backend::{KernelArgs, KernelDef, KernelExecutor, Operand};
use crate::tensor::ops::{ElementwiseOp, Pair, Unary, with_op_scalar};
use crate::{
    BinaryOp, CmpOp, CpuStorage, DType, Error, ExclusiveOperand, ExclusiveTensor, Generator, OpId,
    OpParams, OpResult, OutputSpec, Result, Storage, Tensor, UnaryOp,
};

pub(crate) struct CpuKernel {
    pub(super) definition: &'static KernelDef,
    pub(super) dispatch: KernelDispatch,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KernelDispatch {
    Typed,
    Join,
    Factory(stateful::FactoryKernel),
    Exclusive(stateful::ExclusiveKernel),
    Structured(structured::StructuredKernel),
    UnaryOp(UnaryOp),
    BinaryOp(BinaryOp),
    CmpOp(CmpOp),
    Elementwise(ElementwiseOp),
    Pair(Pair),
    Numeric,
    Affine,
    Elu,
    Pow,
    Powf,
    RoundTo,
    Where,
    BinaryScalar(BinaryOp),
    CompareScalar(CmpOp),
    Softmax,
    Reduction,
    Cumsum,
    Scan(crate::tensor::ops::Scan),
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
        self.structured(inputs, params, expected)
    }
    fn dispatch_factory(
        &self,
        inputs: &[&Tensor],
        params: &OpParams,
        stream: Option<&mut Generator>,
    ) -> Result<Tensor> {
        self.factory(inputs, params, stream)
    }
    fn dispatch_exclusive(
        &self,
        x: &mut ExclusiveTensor,
        other: ExclusiveOperand<'_>,
        params: &OpParams,
    ) -> Result<()> {
        self.exclusive(x, other, params)
    }
    fn dispatch(
        &self,
        operands: &[Operand<'_>],
        args: KernelArgs<'_>,
    ) -> Result<(Storage, Option<Storage>)> {
        use KernelArgs::*;
        use KernelDispatch::*;
        let invalid = || Error::UnsupportedBackendOperation {
            op: self.definition.id.name(),
        };
        let wrap =
            |(a, b): (CpuStorage, Option<CpuStorage>)| (Storage::Cpu(a), b.map(Storage::Cpu));
        let output = match (self.dispatch, operands, args) {
            (UnaryOp(op), [(Storage::Cpu(x), l)], Point(OpParams::None)) => x.unary(l, op)?,
            (BinaryOp(op), [(Storage::Cpu(x), l), (Storage::Cpu(y), r)], Point(OpParams::None)) => {
                x.binary(l, y, r, op)?
            }
            (CmpOp(op), [(Storage::Cpu(x), l), (Storage::Cpu(y), r)], Point(OpParams::None)) => {
                x.cmp(l, y, r, op)?
            }
            (Elementwise(op), [(Storage::Cpu(x), l)], Point(OpParams::None)) => {
                x.elementwise(l, op)?
            }
            (RoundTo, [(Storage::Cpu(x), l)], Point(OpParams::Decimals(n))) => {
                x.elementwise(l, ElementwiseOp::RoundTo(*n))?
            }
            (Affine, [(Storage::Cpu(x), l)], Point(OpParams::Affine { mul, add })) => {
                x.affine(l, *mul, *add)?
            }
            (Elu, [(Storage::Cpu(x), l)], Point(OpParams::Alpha(a))) => x.elu(l, *a)?,
            (Powf, [(Storage::Cpu(x), l)], Point(OpParams::Exponent(e))) => x.powf(l, *e)?,
            (Pow, [(Storage::Cpu(x), l), (Storage::Cpu(y), r)], Point(OpParams::None)) => {
                x.pow(l, y, r)?
            }
            (
                Where,
                [
                    (Storage::Cpu(x), l),
                    (Storage::Cpu(y), r),
                    (Storage::Cpu(z), s),
                ],
                Point(OpParams::None),
            ) => CpuStorage::where_cond(x, l, y, r, z, s)?,
            (Numeric, [(Storage::Cpu(x), l)], Point(p)) => {
                let op = match p {
                    OpParams::NegativeSlope(a) if self.definition.id == OpId::LeakyRelu => {
                        Unary::LeakyRelu(*a)
                    }
                    OpParams::None => Unary::from_id(self.definition.id).ok_or_else(invalid)?,
                    _ => return Err(invalid()),
                };
                x.numeric_unary(l, op, self.definition.id.name())?
            }
            (Pair(op), [(Storage::Cpu(x), l), (Storage::Cpu(y), r)], Point(OpParams::None)) => {
                x.numeric_pair(l, y, r, op, self.definition.id.name())?
            }
            (BinaryScalar(op), [(Storage::Cpu(x), l)], Point(OpParams::Scalar(s))) => {
                with_op_scalar!(*s, |v| x.binary_scalar(l, v, op))?
            }
            (CompareScalar(op), [(Storage::Cpu(x), l)], Point(OpParams::Scalar(s))) => {
                with_op_scalar!(*s, |v| x.cmp_scalar(l, v, op))?
            }
            (Softmax, [(Storage::Cpu(x), l)], Axis(i)) => {
                x.softmax(l, i, None, self.definition.id == OpId::LogSoftmax)?
            }
            (Softmax, [(Storage::Cpu(x), l), (Storage::Cpu(m), r)], Axis(i)) => {
                use crate::backend::native::CpuElement;
                x.softmax(l, i, Some((u8::cpu_storage_as_slice(m)?, r)), false)?
            }
            (Reduction, [(Storage::Cpu(x), l)], Reduce(plan)) => {
                return x.execute_reduction(l, self.definition.id, plan).map(wrap);
            }
            (Cumsum, [(Storage::Cpu(x), l)], Axis(i)) => x.cumsum(l, i)?,
            (Scan(op), [(Storage::Cpu(x), l)], Axis(i)) => return x.scan(l, i, op).map(wrap),
            _ => return Err(invalid()),
        };
        Ok((Storage::Cpu(output), None))
    }

    fn dispatch_join(
        &self,
        inputs: &[&Tensor],
        shape: crate::Shape,
        axis: usize,
    ) -> Result<Tensor> {
        if !matches!(self.dispatch, KernelDispatch::Join) {
            return Err(Error::UnsupportedBackendOperation {
                op: self.definition.id.name(),
            });
        }
        let first = native_input(inputs[0]);
        if !self.supports(inputs[0].dtype()) {
            return Err(Error::UnsupportedDTypeForOp {
                op: self.definition.id.name(),
                dtype: inputs[0].dtype(),
            });
        }
        let operands = inputs.iter().map(|x| native_input(x));
        let output = first.storage.join(operands, &shape, axis)?;
        native_output((output, shape))
    }
}
