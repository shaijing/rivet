//! Resolve an otherwise unknown extent from an immutable captured operand.
//! Keep abstract evaluation storage-free and never fetch a device buffer just
//! to trace a function. Freeze rechecks the same capture against the SSA type.
use super::invalid;
use crate::{
    CpuStorageRef, Device, Error, InferredTensor, OpId, OpParams, Result, Tensor, TensorSpec,
};

pub(super) fn specialize<'a>(
    id: OpId,
    specs: &[TensorSpec],
    params: &OpParams,
    output: &mut InferredTensor,
    capture: impl Fn(usize) -> Option<&'a Tensor>,
) -> Result<()> {
    let operand = match id {
        OpId::MaskSelect | OpId::AdvancedIndex | OpId::RepeatInterleaveCounts => 1,
        OpId::BinCount => 0,
        _ => return Ok(()),
    };
    let Some(t) = capture(operand).filter(|x| !x.is_tracer() && *x.device() == Device::Cpu) else {
        return Ok(());
    };
    let Some(extent) = output.shape.iter_mut().find(|d| d.is_none()) else {
        return Ok(());
    };
    let n = t.with_cpu_storage(|data, layout| {
        let (split, len, step) = layout.strided_suffix(0);
        let copies = if step == 0 { len } else { 1 };
        let mut total = 0usize;
        for base in layout.block_offsets(split) {
            for i in 0..len / copies {
                let j = base + i * step;
                let value = match data {
                    CpuStorageRef::U8(a) => i64::from(a[j]),
                    CpuStorageRef::I16(a) => i64::from(a[j]),
                    CpuStorageRef::U32(a) => i64::from(a[j]),
                    CpuStorageRef::I32(a) => i64::from(a[j]),
                    CpuStorageRef::I64(a) => a[j],
                    _ => return Err(invalid("expected integer capture")),
                };
                let v = usize::try_from(value).map_err(|_| invalid("negative count or label"))?;
                if id == OpId::BinCount {
                    total = total.max(v.checked_add(1).ok_or(Error::ShapeElementCountOverflow)?);
                } else {
                    let count = if id == OpId::RepeatInterleaveCounts {
                        v
                    } else {
                        usize::from(v != 0)
                    };
                    total = count
                        .checked_mul(copies)
                        .and_then(|n| total.checked_add(n))
                        .ok_or(Error::ShapeElementCountOverflow)?;
                }
            }
        }
        Ok(total)
    })?;
    *extent = Some(match params {
        OpParams::BinCount {
            minlength,
            max_bins,
        } => {
            if n > *max_bins {
                return Err(invalid("captured labels exceed max_bins"));
            }
            n.max(*minlength)
        }
        _ if id == OpId::RepeatInterleaveCounts => n,
        _ => {
            let broadcast = specs[0].shape.broadcast_shape_binary_op(t.shape())?;
            let factor = broadcast
                .checked_elem_count()?
                .checked_div(t.elem_count())
                .unwrap_or(0);
            n * factor
        }
    });
    output
        .concrete()
        .ok_or_else(|| invalid("incomplete captured shape"))?
        .shape
        .checked_elem_count()?;
    Ok(())
}
