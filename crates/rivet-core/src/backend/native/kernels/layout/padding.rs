//! One typed pass over the final output. Only the outer coordinates require
//! remapping. Each unaffected inner run keeps its original element stride.
use crate::CpuStorage;
use crate::TensorElement;
use crate::backend::native::CpuElement;
use crate::backend::native::adapter::{native_output, parts};
use crate::tensor::ValidatedValues;
use crate::{LayoutRef, PadMode, Result, Shape};
use crate::{PrimitiveOp, primitives};

use crate::OpParams;
use crate::tensor::ops::with_op_scalar;

cpu_kernels! { KERNELS;
    ALL => [
        MaskFill: Structured(|[x, mask], OpParams::Scalar(value), _shape|
            with_op_scalar!(*value, |v| primitives::MaskFill.eager([x, mask], v))),
        Pad: Structured(|[x], OpParams::Pad { padding, mode }, _shape|
            primitives::Pad.eager([x], (padding, *mode))),
        StackPadded: Output(|xs, OpParams::StackPadded { sample_shape, fill }|
            with_op_scalar!(*fill, |v| primitives::StackPadded.eager(xs, (sample_shape, v)))),
        PadConstant: Structured(|[x], OpParams::PadConstant { padding, value }, _shape|
            with_op_scalar!(*value, |v| primitives::PadConstant.eager([x], (padding, v)))),
        PadWithSame: Structured(|[x], OpParams::PadAxis { dim, left, right }, _shape|
            primitives::PadWithSame.eager([x], (x.normalize_axis(*dim)?, *left, *right))),
        PadWithZeros: Structured(|[x], OpParams::PadAxis { dim, left, right }, _shape|
            primitives::PadWithZeros.eager([x], (x.normalize_axis(*dim)?, *left, *right))),
    ],
}

#[derive(Clone, Copy)]
enum Mode<T> {
    Constant(T),
    Edge,
    Reflect,
}

impl<T> Mode<T> {
    // A missing source coordinate indicates a constant-fill position.
    // Reflection widths are checked against the axis before dispatch.
    fn source(&self, pos: usize, before: usize, size: usize) -> Option<usize> {
        if pos < before {
            return match self {
                Self::Constant(_) => None,
                Self::Edge => Some(0),
                Self::Reflect => Some(before - pos),
            };
        }
        let index = pos - before;
        if index < size {
            return Some(index);
        }
        match self {
            Self::Constant(_) => None,
            Self::Edge => Some(size - 1),
            Self::Reflect => Some(size - 2 - (index - size)),
        }
    }
}

impl CpuStorage {
    pub(super) fn pad_boundary(
        &self,
        layout: LayoutRef<'_>,
        shape: &Shape,
        widths: &[(usize, usize)],
        boundary: PadMode,
    ) -> Result<Self> {
        macro_rules! run {
            ($values:expr) => {{
                let mode = match boundary {
                    PadMode::Zero => Mode::Constant(Default::default()),
                    PadMode::Edge => Mode::Edge,
                    PadMode::Reflect => Mode::Reflect,
                };
                pad($values.as_slice(), layout, shape, widths, mode)
            }};
        }
        match self {
            Self::U8(v) => run!(v),
            Self::U32(v) => run!(v),
            Self::I16(v) => run!(v),
            Self::I32(v) => run!(v),
            Self::I64(v) => run!(v),
            Self::BF16(v) => run!(v),
            Self::F16(v) => run!(v),
            Self::F32(v) => run!(v),
            Self::F64(v) => run!(v),
        }
    }
}

pub(super) fn pad_constant<T: CpuElement>(
    values: &[T],
    layout: LayoutRef<'_>,
    shape: &Shape,
    widths: &[(usize, usize)],
    fill: T,
) -> Result<CpuStorage> {
    pad(values, layout, shape, widths, Mode::Constant(fill))
}

fn pad<T: CpuElement>(
    values: &[T],
    layout: LayoutRef<'_>,
    shape: &Shape,
    widths: &[(usize, usize)],
    mode: Mode<T>,
) -> Result<CpuStorage> {
    let values = ValidatedValues::new(values, layout)?;
    let count = shape.checked_elem_count()?;
    T::into_cpu_storage_writer(count, |writer| {
        let out = &mut writer.builder;
        if count == 0 {
            return Ok(());
        }
        if let Mode::Constant(fill) = mode
            && layout.elem_count() == 0
        {
            return out.extend_repeated(fill, count);
        }

        // The tensor layer has expanded the padding to full rank, validated
        // each boundary and returned early for padding that leaves all axes intact.
        let last = widths
            .iter()
            .rposition(|&p| p != (0, 0))
            .expect("nonzero padding");
        let (split, len, step) = layout.strided_suffix(last);
        let (left, right) = if split == last { widths[last] } else { (0, 0) };
        let tail = if split == last {
            len / layout.dims()[last]
        } else {
            1
        };
        let row_len = len + (left + right) * tail;
        let mut coords = vec![0usize; split];
        for _ in 0..count / row_len {
            let base =
                coords
                    .iter()
                    .enumerate()
                    .try_fold(layout.start_offset(), |base, (axis, &pos)| {
                        let index = mode.source(pos, widths[axis].0, layout.dims()[axis])?;
                        Some(base + index * layout.stride()[axis])
                    });
            if let Some(base) = base {
                let size = layout.dims()[last];
                let border = |out: &mut crate::backend::native::storage::AlignedBufferBuilder<
                    T,
                >,
                              start: usize,
                              width: usize|
                 -> Result<()> {
                    if width == 0 {
                        return Ok(());
                    }
                    if let Mode::Constant(fill) = mode {
                        return out.extend_repeated(fill, width * tail);
                    }
                    for pos in start..start + width {
                        let index = mode
                            .source(pos, left, size)
                            .expect("edge and reflect have source elements");
                        values.append_run(out, base + index * layout.stride()[last], tail, step)?;
                    }
                    Ok(())
                };
                border(out, 0, left)?;
                values.append_run(out, base, len, step)?;
                border(out, left + size, right)?;
            } else if let Mode::Constant(fill) = mode {
                out.extend_repeated(fill, row_len)?;
            }
            for axis in (0..split).rev() {
                coords[axis] += 1;
                if coords[axis] < shape.dims()[axis] {
                    break;
                }
                coords[axis] = 0;
            }
        }
        Ok(())
    })
}

cpu_kernels!(@bind internal_kernel Pad (x, shape, widths, mode) {
    let (a, l) = parts(x);
    native_output((a.pad_boundary(l, &shape, widths, mode)?, shape))
});

cpu_kernels!(@bind internal_kernel PadConstant<T: TensorElement> (x, shape, widths, value) {
    let (a, l) = parts(x);
    native_output((
        pad_constant(T::cpu_storage_as_slice(a)?, l, &shape, widths, value)?,
        shape,
    ))
});
