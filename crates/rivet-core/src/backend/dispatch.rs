//! Typed dispatch for operations migrated to the kernel registry.
use super::KernelDef;
use crate::tensor::ops::{ElementwiseOp, Pair, Unary, infer::ReductionPlan, with_op_scalar};
use crate::{BinaryOp, CmpOp, CpuStorage, Error, Layout, OpId, OpParams, Result, Storage, UnaryOp};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KernelDispatch {
    Typed,
    Factory(super::stateful::FactoryKernel),
    Exclusive(super::stateful::ExclusiveKernel),
    Structured(super::structured::StructuredKernel),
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

pub(crate) enum KernelArgs<'a> {
    Point(&'a OpParams),
    Axis(usize),
    Reduce(&'a ReductionPlan),
}

pub(crate) type Operand<'a> = (&'a Storage, &'a Layout);

impl KernelDef {
    pub(crate) fn dispatch(
        &self,
        operands: &[Operand<'_>],
        args: KernelArgs<'_>,
    ) -> Result<(Storage, Option<Storage>)> {
        use KernelArgs::*;
        use KernelDispatch::*;
        let invalid = || Error::UnsupportedBackendOperation { op: self.id.name() };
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
                    OpParams::NegativeSlope(a) if self.id == OpId::LeakyRelu => {
                        Unary::LeakyRelu(*a)
                    }
                    OpParams::None => Unary::from_id(self.id).ok_or_else(invalid)?,
                    _ => return Err(invalid()),
                };
                x.numeric_unary(l, op, self.id.name())?
            }
            (Pair(op), [(Storage::Cpu(x), l), (Storage::Cpu(y), r)], Point(OpParams::None)) => {
                x.numeric_pair(l, y, r, op, self.id.name())?
            }
            (BinaryScalar(op), [(Storage::Cpu(x), l)], Point(OpParams::Scalar(s))) => {
                with_op_scalar!(*s, |v| x.binary_scalar(l, v, op))?
            }
            (CompareScalar(op), [(Storage::Cpu(x), l)], Point(OpParams::Scalar(s))) => {
                with_op_scalar!(*s, |v| x.cmp_scalar(l, v, op))?
            }
            (Softmax, [(Storage::Cpu(x), l)], Axis(i)) => {
                x.softmax(l, i, None, self.id == OpId::LogSoftmax)?
            }
            (Softmax, [(Storage::Cpu(x), l), (Storage::Cpu(m), r)], Axis(i)) => {
                use crate::backend::native::CpuElement;
                x.softmax(l, i, Some((u8::cpu_storage_as_slice(m)?, r)), false)?
            }
            (Reduction, [(Storage::Cpu(x), l)], Reduce(plan)) => {
                return x.execute_reduction(l, self.id, plan).map(wrap);
            }
            (Cumsum, [(Storage::Cpu(x), l)], Axis(i)) => x.cumsum(l, i)?,
            (Scan(op), [(Storage::Cpu(x), l)], Axis(i)) => return x.scan(l, i, op).map(wrap),
            _ => return Err(invalid()),
        };
        Ok((Storage::Cpu(output), None))
    }
}
