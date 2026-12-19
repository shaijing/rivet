//! Validate host-visible arguments and resolve identities before compiling.
//! In particular, XLA may eliminate an operation with zero output elements.

use crate::{Error, OpId, OpParams, Result, Tensor};

pub(super) fn check(id: OpId, xs: &[&Tensor], p: &OpParams) -> Result<Option<Vec<Tensor>>> {
    use crate::OpId::*;
    let x = xs[0];
    let dtype = x.dtype();
    let identity = || Ok(Some(vec![x.clone()]));
    let scalar = |s: crate::OpScalar| {
        if s.dtype() != dtype {
            Err(Error::UnexpectedDType {
                expected: dtype,
                actual: s.dtype(),
            })
        } else {
            Ok(())
        }
    };
    match (id, p) {
        (Einsum, OpParams::Equation(eq)) if xs.len() == 1 => {
            if let Some(view) = crate::tensor::ops::contractions::einsum_view(x, eq)? {
                return Ok(Some(vec![view]));
            }
        }
        (MaskFill, OpParams::Scalar(s)) => scalar(*s)?,
        (Pad | PadConstant, _) => {
            let (padding, mode) = match p {
                OpParams::Pad { padding, mode } => (padding, *mode),
                OpParams::PadConstant { padding, value } => {
                    scalar(*value)?;
                    (padding, crate::PadMode::Zero)
                }
                _ => return Err(Error::Ir("invalid padding parameters".into())),
            };
            x.pad_impl(padding, mode, |_, _| Ok(x.clone()))?;
            if padding.iter().all(|&v| v == (0, 0)) {
                return identity();
            }
        }
        (_, OpParams::PadAxis { dim, left, right }) => {
            x.dim(*dim as usize)?;
            if *left == 0 && *right == 0 {
                return identity();
            }
            if id == PadWithSame && x.elem_count() == 0 {
                return Err(Error::EmptyTensorForOp { op: id.name() });
            }
        }
        (NanToNum, _) if dtype.is_int() => return identity(),
        (Affine | Powf | Elu, _) if x.elem_count() == 0 => return identity(),
        (Cumsum | ProdAll, _) if x.rank() == 0 => return identity(),
        (
            SumDims | ProdDims | MinDims | MaxDims | MeanDims | LogSumExp | LogSumExpDims
            | LogSumExpKeepdim,
            OpParams::Dims(dims) | OpParams::DimsKeep { dims, .. },
        ) if dims.is_empty() => return identity(),
        (_, OpParams::Roll { shift, dim }) => {
            let n = x.dim(*dim as usize)?;
            if x.elem_count() == 0 || (shift.unsigned_abs() as usize).is_multiple_of(n) {
                return identity();
            }
        }
        (_, OpParams::RollDims { shifts, dims }) => {
            if shifts.len() != dims.len() {
                return Err(Error::InvalidArgument {
                    op: id.name(),
                    reason: "roll requires matching shift and axis counts",
                });
            }
            if dims.is_empty() {
                return identity();
            }
        }
        (Softmax | LogSoftmax | MaskedSoftmax, OpParams::Dim(dim)) => {
            x.dim(*dim as usize)?;
        }
        (_, OpParams::Close { rtol, atol, .. })
            if [*rtol, *atol].iter().any(|v| !v.is_finite() || *v < 0.) =>
        {
            return Err(Error::InvalidTolerance);
        }
        (_, OpParams::Quantile { q, .. }) if !(0.0..=1.).contains(q) => {
            return Err(Error::InvalidQuantile {
                op: id.name(),
                upper: 1,
                value: *q,
            });
        }
        (_, OpParams::Percentile { p, .. }) if !(0.0..=100.).contains(p) => {
            return Err(Error::InvalidQuantile {
                op: id.name(),
                upper: 100,
                value: *p,
            });
        }
        (BitwiseLeftShiftScalar | BitwiseRightShiftScalar, OpParams::Scalar(s))
            if s.dtype() == dtype =>
        {
            if let Some(value) = s.integer()
                && !(0..(dtype.size_in_bytes() * 8) as i64).contains(&value)
            {
                return Err(Error::InvalidIntegerOperand {
                    op: id.name(),
                    value,
                    reason: "shift count must be nonnegative and less than the element width",
                });
            }
        }
        _ => {}
    }
    if xs
        .iter()
        .any(|t| t.dims().iter().any(|&d| d > i64::MAX as usize))
        || matches!(p,OpParams::Repeats(v) if v.iter().any(|&d|d>i64::MAX as usize))
    {
        let specs = xs.iter().map(|t| t.spec().clone()).collect::<Vec<_>>();
        let plan = crate::ir::primitive_program(id, &specs, p.clone(), None)?;
        // A broadcast of a scalar can exceed StableHLO's signed extent
        // limit. Its median and first k tied indices are known from layout.
        if x.rank() == 1 && x.stride()?[0] == 0 {
            if let OpParams::TopK { k, .. } = p
                && id == ArgTopK
            {
                return Ok(Some(vec![Tensor::arange(
                    0i64,
                    i64::try_from(*k).map_err(|_| Error::ShapeElementCountOverflow)?,
                    x.device(),
                )?]));
            }
            if id == Median
                && let Some(out) = plan.outputs().next()
            {
                return Ok(Some(vec![x.narrow(0, 0, 1)?.reshape(&out.shape)?]));
            }
        }
        if plan.outputs().all(|s| s.shape.elem_count() == 0) {
            return plan
                .outputs()
                .map(|s| Tensor::zeros(&s.shape, s.dtype, &s.device))
                .collect::<Result<Vec<_>>>()
                .map(Some);
        }
    }
    Ok(None)
}
