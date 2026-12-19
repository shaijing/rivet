//! Resolve an otherwise unknown extent from an immutable captured operand.
//! Keep abstract evaluation storage-free and never fetch a device buffer just
//! to trace a function. Freeze rechecks the same capture against the SSA type.

use crate::ir::invalid;
use crate::{Error, OpId, OpParams, Result, Tensor, TensorSpec};

/// Only this operand's values affect the output shape. All other operands
/// contribute metadata, even when they are produced by expensive subgraphs.
pub(super) fn shape_operand(id: OpId) -> Option<usize> {
    match id {
        OpId::MaskSelect | OpId::AdvancedIndex | OpId::RepeatInterleaveCounts => Some(1),
        OpId::BinCount
        | OpId::LengthsToMask
        | OpId::Argwhere
        | OpId::Nonzero
        | OpId::UniqueWithCounts => Some(0),
        _ => None,
    }
}

pub(super) fn extent(
    id: OpId,
    specs: &[TensorSpec],
    params: &OpParams,
    t: &Tensor,
) -> Result<usize> {
    match id {
        OpId::Argwhere | OpId::Nonzero => return t.nonzero_len(),
        OpId::UniqueWithCounts => return t.unique_len(),
        OpId::MaskSelect | OpId::AdvancedIndex => {
            let broadcast = specs[0].shape.broadcast_shape_binary_op(t.shape())?;
            let factor = broadcast
                .checked_elem_count()?
                .checked_div(t.elem_count())
                .unwrap_or(0);
            return Ok(t.nonzero_len()? * factor);
        }
        _ => {}
    }
    fn extent<T: crate::TensorElement + Into<i64>>(t: &Tensor, id: OpId) -> Result<usize> {
        let data = t.cpu_slice::<T>()?;
        let layout = t.layout()?;
        let (split, len, step) = layout.strided_suffix(0);
        let copies = if step == 0 { len } else { 1 };
        let mut total = 0usize;
        for base in layout.block_offsets(split) {
            for i in 0..len / copies {
                let j = base + i * step;
                let value: i64 = data[j].into();
                let v = usize::try_from(value).map_err(|_| Error::InvalidArgument {
                    op: id.name(),
                    reason: "negative count or label",
                })?;
                if id == OpId::LengthsToMask {
                    total = total.max(v);
                } else if id == OpId::BinCount {
                    total = total.max(v.checked_add(1).ok_or(Error::ShapeElementCountOverflow)?);
                } else {
                    total = v
                        .checked_mul(copies)
                        .and_then(|n| total.checked_add(n))
                        .ok_or(Error::ShapeElementCountOverflow)?;
                }
            }
        }
        Ok(total)
    }
    let n = match t.dtype() {
        crate::DType::U8 => extent::<u8>(t, id),
        crate::DType::I16 => extent::<i16>(t, id),
        crate::DType::U32 => extent::<u32>(t, id),
        crate::DType::I32 => extent::<i32>(t, id),
        crate::DType::I64 => extent::<i64>(t, id),
        _ => return Err(invalid("expected integer capture")),
    }?;
    Ok(match params {
        OpParams::BinCount {
            minlength,
            max_bins,
        } => {
            if n > *max_bins {
                return Err(Error::InvalidArgument {
                    op: id.name(),
                    reason: "captured labels exceed max_bins",
                });
            }
            n.max(*minlength)
        }
        _ => n,
    })
}
