//! Last-axis argsort with strided inputs.
use crate::StridedIndex;
use crate::host_kernels::storage::HostStorage;
use crate::host_kernels::{AlignedBuffer, AlignedBufferBuilder};
use crate::tensor::ValidatedValues;
use crate::{Error, LayoutRef, Result};

pub(super) trait ArgsortOps: Sized {
    fn argsort_last_dim(&self, layout: LayoutRef<'_>, descending: bool) -> Result<Self>;
}

impl ArgsortOps for HostStorage {
    fn argsort_last_dim(&self, layout: LayoutRef<'_>, descending: bool) -> Result<Self> {
        let indices = match self {
            Self::U8(values) => argsort_rows(values, layout, descending),
            Self::U32(values) => argsort_rows(values, layout, descending),
            Self::I16(values) => argsort_rows(values, layout, descending),
            Self::I32(values) => argsort_rows(values, layout, descending),
            Self::I64(values) => argsort_rows(values, layout, descending),
            Self::BF16(values) => argsort_rows(values, layout, descending),
            Self::F16(values) => argsort_rows(values, layout, descending),
            Self::F32(values) => argsort_rows(values, layout, descending),
            Self::F64(values) => argsort_rows(values, layout, descending),
        }?;
        Ok(Self::I64(indices))
    }
}
fn argsort_rows<T: Copy + PartialOrd>(
    values: &[T],
    layout: LayoutRef<'_>,
    descending: bool,
) -> Result<AlignedBuffer<i64>> {
    let (&width, outer) = layout
        .dims()
        .split_last()
        .ok_or(Error::InvalidDim { dim: 0, rank: 0 })?;
    let values = ValidatedValues::new(values, layout)?;
    let count = layout.checked_elem_count()?;
    let mut output = AlignedBufferBuilder::new(count)?;
    if count == 0 {
        return output.finish().map_err(Into::into);
    }
    // The allocated I64 output bounds each row's indices below i64::MAX.
    for _ in 0..count / width {
        output.extend_exact((0..width).map(|i| i as i64))?;
    }
    let mut output = output.finish()?;
    let stride = layout.stride()[outer.len()];
    let bases = StridedIndex::new(
        outer,
        &layout.stride()[..outer.len()],
        layout.start_offset(),
    );
    for (row, base) in output.as_mut_slice().chunks_exact_mut(width).zip(bases) {
        // Break ties by the original index for a stable result without scratch space.
        row.sort_unstable_by(|&i, &j| {
            let a = values.read(base + i as usize * stride);
            let b = values.read(base + j as usize * stride);
            super::ordering::compare(a, b, descending).then(i.cmp(&j))
        });
    }
    Ok(output)
}
