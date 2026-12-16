//! Storage adapters for pointwise kernels and softmax.
use super::StorageResult;
use crate::backend::Operand;
use crate::tensor::ops::{ElementwiseOp, Pair, Unary, with_op_scalar};
use crate::{BinaryOp, CmpOp, CpuStorage, Error, OpId, OpParams, Storage::Cpu, UnaryOp};

macro_rules! point {
    ($name:ident, $id:ident, [$($x:ident $l:ident),+], $params:pat $(, $op:ident: $ty:ty)? => $body:expr) => {
        pub(in crate::backend::native) fn $name(
            $id: OpId, inputs: &[Operand<'_>], params: &OpParams $(, $op: $ty)?
        ) -> StorageResult {
            let ([$((Cpu($x), $l)),+], $params) = (inputs, params) else {
                return Err(Error::UnsupportedBackendOperation { op: $id.name() });
            };
            Ok((Cpu($body?), None))
        }
    };
}

point!(unary, id, [x l], OpParams::None, op: UnaryOp => x.unary(l, op));
point!(binary, id, [x l, y r], OpParams::None, op: BinaryOp => x.binary(l, y, r, op));
point!(compare, id, [x l, y r], OpParams::None, op: CmpOp => x.cmp(l, y, r, op));
point!(elementwise, id, [x l], OpParams::None, op: ElementwiseOp => x.elementwise(l, op));
point!(round_to, id, [x l], OpParams::Decimals(n) => x.elementwise(l, ElementwiseOp::RoundTo(*n)));
point!(affine, id, [x l], OpParams::Affine { mul, add } => x.affine(l, *mul, *add));
point!(elu, id, [x l], OpParams::Alpha(a) => x.elu(l, *a));
point!(powf, id, [x l], OpParams::Exponent(e) => x.powf(l, *e));
point!(pow, id, [x l, y r], OpParams::None => x.pow(l, y, r));
point!(where_cond, id, [x l, y r, z s], OpParams::None => CpuStorage::where_cond(x, l, y, r, z, s));
point!(numeric, id, [x l], OpParams::None, op: Unary => x.numeric_unary(l, op, id.name()));
point!(leaky_relu, id, [x l], OpParams::NegativeSlope(a) => x.numeric_unary(l, Unary::LeakyRelu(*a), id.name()));
point!(pair, id, [x l, y r], OpParams::None, op: Pair => x.numeric_pair(l, y, r, op, id.name()));
point!(binary_scalar, id, [x l], OpParams::Scalar(s), op: BinaryOp => with_op_scalar!(*s, |v| x.binary_scalar(l, v, op)));
point!(compare_scalar, id, [x l], OpParams::Scalar(s), op: CmpOp => with_op_scalar!(*s, |v| x.cmp_scalar(l, v, op)));

pub(in crate::backend::native) fn softmax(
    id: OpId,
    inputs: &[Operand<'_>],
    axis: usize,
    log: bool,
) -> StorageResult {
    use crate::backend::native::CpuElement;
    let output = match inputs {
        [(Cpu(x), l)] => x.softmax(l, axis, None, log)?,
        [(Cpu(x), l), (Cpu(m), r)] => {
            x.softmax(l, axis, Some((u8::cpu_storage_as_slice(m)?, r)), log)?
        }
        _ => return Err(Error::UnsupportedBackendOperation { op: id.name() }),
    };
    Ok((Cpu(output), None))
}
