//! PJRT propagates CPU FFI failures as strings. Keep a machine-readable
//! suffix for eager callers and a readable diagnostic for exported programs.
use crate::{DType, Error, OpId};
use rivet_pjrt::ffi::FfiError;

const MARK: &str = " [rivet:v1:";
pub(super) fn report(e: Error) -> FfiError {
    use Error::*;
    let tag = match &e {
        DivisionByZero { .. } => "div".into(),
        InvalidDecimals { decimals, .. } => format!("decimals:{decimals}"),
        RoundingOverflow { .. } => "round".into(),
        SingularPivot { index } => format!("pivot:{index}"),
        NotPositiveDefinite { minor } => format!("minor:{minor}"),
        SingularMatrix { index } => format!("diag:0:{index}"),
        BatchedSingularMatrix { batch, index } => format!("diag:{batch}:{index}"),
        InvalidIndex { index, size, .. } => format!("index:{index}:{size}"),
        InvalidIntegerOperand { value, .. } => format!("int:{value}"),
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
        use Error::*;
        let (text, tag) = message.rsplit_once(MARK)?;
        let mut parts = tag.split_once(']')?.0.split(':');
        let op = id.name();
        Some(match parts.next()? {
            "dtype" => UnsupportedDTypeForOp { op, dtype },
            "div" => DivisionByZero { dtype },
            "decimals" => InvalidDecimals {
                decimals: parts.next()?.parse().ok()?,
                dtype,
            },
            "round" => RoundingOverflow { dtype },
            "pivot" => SingularPivot {
                index: parts.next()?.parse().ok()?,
            },
            "minor" => NotPositiveDefinite {
                minor: parts.next()?.parse().ok()?,
            },
            "diag" => {
                let batch = parts.next()?.parse().ok()?;
                let index = parts.next()?.parse().ok()?;
                if matches!(
                    id,
                    OpId::BatchTriangularSolve | OpId::BatchTriangularSolveVector
                ) {
                    BatchedSingularMatrix { batch, index }
                } else {
                    SingularMatrix { index }
                }
            }
            "index" => InvalidIndex {
                op,
                index: parts.next()?.parse().ok()?,
                size: parts.next()?.parse().ok()?,
            },
            "negative" => NegativeIndex {
                op,
                value: parts.next()?.parse().ok()?,
            },
            "int" => InvalidIntegerOperand {
                op,
                value: parts.next()?.parse().ok()?,
                reason: if dtype.is_int() {
                    "integer bases require nonnegative exponents"
                } else {
                    "floating bases require a signed 32-bit exponent"
                },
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
