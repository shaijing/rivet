//! PJRT propagates CPU FFI failures as strings. Keep a machine-readable
//! suffix for eager callers and a readable diagnostic for exported programs.

use rivet_pjrt::ffi::FfiError;

use crate::{DType, Error, OpId};

const MARK: &str = " [rivet:v1:";
pub(super) fn report(e: Error) -> FfiError {
    use crate::Error::*;
    let tag = match &e {
        SingularPivot { index } => format!("pivot:{index}"),
        InvalidIndex { index, size, .. } => format!("index:{index}:{size}"),
        NegativeIndex { value, .. } => format!("negative:{value}"),
        InvalidClassIndex { label, num_classes } => format!("class:{label}:{num_classes}"),
        InvalidSlice { .. } => "slice".into(),
        InvalidArgument { .. } | InvalidIndexing { .. } => "argument".into(),
        UnsupportedDTypeForOp { .. } => "dtype".into(),
        _ => return FfiError::invalid_argument(e.to_string()),
    };
    FfiError::invalid_argument(format!("{e}{MARK}{tag}]"))
}

pub(super) fn restore(err: rivet_pjrt::Error, id: OpId, dtype: DType) -> Error {
    fn decode(message: &str, id: OpId, dtype: DType) -> Option<Error> {
        use crate::Error::*;
        let (text, tag) = message.rsplit_once(MARK)?;
        let mut parts = tag.split_once(']')?.0.split(':');
        let op = id.name();
        Some(match parts.next()? {
            "dtype" => UnsupportedDTypeForOp { op, dtype },
            "pivot" => SingularPivot {
                index: parts.next()?.parse().ok()?,
            },
            "index" => InvalidIndex {
                op,
                index: parts.next()?.parse().ok()?,
                size: parts.next()?.parse().ok()?,
            },
            "negative" => NegativeIndex {
                op,
                value: parts.next()?.parse().ok()?,
            },
            "class" => InvalidClassIndex {
                label: parts.next()?.parse().ok()?,
                num_classes: parts.next()?.parse().ok()?,
            },
            "slice" => InvalidSlice {
                reason: "tensor index out of range",
            },
            "argument" => KernelArgument(text.strip_prefix("PJRT: ").unwrap_or(text).to_owned()),
            _ => return None,
        })
    }
    decode(&err.to_string(), id, dtype).unwrap_or(Error::Pjrt(err))
}

// Only after a failed device check, recover the location for eager Rust errors.
// XLA can replace the entire failed factor with NaNs, losing the minor index.
pub(super) fn matrix_error(id: OpId, xs: &[&crate::Tensor]) -> Option<Error> {
    use rivet_kernels::lapack::Factor;
    let a = xs[0];
    let n = *a.dims().last()?;
    if matches!(id, OpId::Solve | OpId::Inv) {
        let a = a.cpu().ok()?;
        let err = match a.dtype() {
            DType::F32 => f32::inverse(n, &mut a.to_vec::<f32>().ok()?),
            DType::F64 => f64::inverse(n, &mut a.to_vec::<f64>().ok()?),
            _ => return None,
        }
        .err()?;
        return Some(err.into());
    }
    if id == OpId::Cholesky {
        let a = a.cpu().ok()?;
        let err = match a.dtype() {
            DType::F32 => f32::potrf(n, &mut a.to_vec::<f32>().ok()?),
            DType::F64 => f64::potrf(n, &mut a.to_vec::<f64>().ok()?),
            _ => return None,
        }
        .err()?;
        return Some(err.into());
    }
    let batched = matches!(
        id,
        OpId::BatchTriangularSolve | OpId::BatchTriangularSolveVector
    );
    let diagonal = a.diagonal(0, a.rank() - 2, a.rank() - 1).ok()?.cpu().ok()?;
    let diagonal = if batched {
        let b = xs[1];
        let rank = b.rank()
            - if id == OpId::BatchTriangularSolveVector {
                1
            } else {
                2
            };
        let left = crate::Shape::from(&a.dims()[..a.rank() - 2]);
        let right = crate::Shape::from(&b.dims()[..rank]);
        let mut shape = left.broadcast_shape_binary_op(&right).ok()?.dims().to_vec();
        shape.push(n);
        diagonal.broadcast_as(shape).ok()?
    } else {
        diagonal
    };
    let pos = match diagonal.dtype() {
        DType::F32 => diagonal.to_vec::<f32>().ok()?.iter().position(|&v| v == 0.),
        DType::F64 => diagonal.to_vec::<f64>().ok()?.iter().position(|&v| v == 0.),
        _ => None,
    }?;
    Some(if batched {
        Error::BatchedSingularMatrix {
            batch: pos / n,
            index: pos % n,
        }
    } else {
        Error::SingularMatrix { index: pos }
    })
}

pub(super) fn class_error(x: &crate::Tensor, p: &crate::OpParams) -> Option<Error> {
    use crate::OpParams::{Count, OneHotAs, OneHotFill};
    let (num_classes, ignore) = match *p {
        Count(n) => (n, None),
        OneHotAs {
            num_classes,
            ignore_index,
            ..
        }
        | OneHotFill {
            num_classes,
            ignore_index,
            ..
        } => (num_classes, ignore_index),
        _ => return None,
    };
    let label = x
        .cpu()
        .ok()?
        .to_dtype(DType::I64)
        .ok()?
        .to_vec::<i64>()
        .ok()?
        .into_iter()
        .find(|&v| Some(v) != ignore && (v < 0 || v as usize >= num_classes))?;
    Some(Error::InvalidClassIndex { label, num_classes })
}
