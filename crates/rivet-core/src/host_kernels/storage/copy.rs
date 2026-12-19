//! Copy logical runs from validated layouts into the final allocation.
use crate::host_kernels::storage::buffer::{AlignedBuffer, AlignedBufferBuilder};
use crate::host_kernels::storage::{HostStorage, aligned};
use crate::tensor::ValidatedValues;
use crate::{Error, LayoutRef, Result};
pub(in crate::host_kernels) fn checked_slice<T>(
    data: &[T],
    start: usize,
    end: usize,
) -> Result<&[T]> {
    data.get(start..end).ok_or(Error::StorageOutOfBounds)
}

impl<T: Copy> ValidatedValues<'_, T> {
    #[inline]
    pub(crate) fn append_run(
        &self,
        output: &mut AlignedBufferBuilder<T>,
        start: usize,
        len: usize,
        step: usize,
    ) -> Result<()> {
        match step {
            1 => output.extend_from_slice(self.block(start, len)?),
            0 => output.extend_repeated(self.read(start), len),
            _ => output.extend_exact((0..len).map(|i| self.read(start + i * step))),
        }
        .map_err(Into::into)
    }

    /// Append a sequence of runs in logical order. Offsets must
    /// come from the validated layout, possibly restricted to a subview.
    pub(crate) fn append_blocks(
        &self,
        output: &mut AlignedBufferBuilder<T>,
        starts: impl ExactSizeIterator<Item = usize>,
        len: usize,
        step: usize,
    ) -> Result<()> {
        if len == 1 {
            output
                .extend_exact(starts.map(|offset| self.read(offset)))
                .map_err(Into::into)
        } else {
            for start in starts {
                self.append_run(output, start, len, step)?;
            }
            Ok(())
        }
    }

    fn append_strided(
        &self,
        output: &mut AlignedBufferBuilder<T>,
        layout: LayoutRef<'_>,
    ) -> Result<()> {
        if layout.elem_count() == 0 {
            return Ok(());
        }
        let (split, len, step) = layout.strided_suffix(0);
        self.append_blocks(output, layout.block_offsets(split), len, step)
    }
}

pub(crate) trait AppendLayout<T> {
    fn append_layout(&mut self, values: &[T], layout: LayoutRef<'_>) -> Result<()>;
}
impl<T: Copy> AppendLayout<T> for AlignedBufferBuilder<T> {
    /// A checked slice covers the entire dense view. Only strided iteration
    /// needs a separate bounds proof before performing unchecked reads.
    fn append_layout(&mut self, values: &[T], layout: LayoutRef<'_>) -> Result<()> {
        if let Some((start, end)) = layout.contiguous_offsets() {
            return self
                .extend_from_slice(checked_slice(values, start, end)?)
                .map_err(Into::into);
        }
        ValidatedValues::new(values, layout)?.append_strided(self, layout)
    }
}

pub(in crate::host_kernels) fn copy_logical<T: Copy>(
    values: &[T],
    layout: LayoutRef<'_>,
) -> Result<AlignedBuffer<T>> {
    if let Some((start, end)) = layout.contiguous_offsets() {
        return AlignedBuffer::from_slice(checked_slice(values, start, end)?).map_err(Into::into);
    }
    let values = ValidatedValues::new(values, layout)?;
    let mut output = AlignedBufferBuilder::new(layout.elem_count())?;
    values.append_strided(&mut output, layout)?;
    output.finish().map_err(Into::into)
}

pub(crate) trait CopyLogical: Sized {
    fn copy_logical(&self, layout: LayoutRef<'_>) -> Result<Self>;
}
impl CopyLogical for HostStorage {
    fn copy_logical(&self, layout: LayoutRef<'_>) -> Result<Self> {
        macro_rules! dispatch {
            ($variant:ident, $ty:ty) => {
                if let Self::$variant(values) = self {
                    Ok(Self::$variant(aligned(copy_logical(values, layout)?)?))
                } else {
                    unreachable!()
                }
            };
        }

        match self {
            Self::U8(_) => dispatch!(U8, u8),
            Self::U32(_) => dispatch!(U32, u32),
            Self::I16(_) => dispatch!(I16, i16),
            Self::I32(_) => dispatch!(I32, i32),
            Self::I64(_) => dispatch!(I64, i64),
            Self::BF16(_) => dispatch!(BF16, bf16),
            Self::F16(_) => dispatch!(F16, f16),
            Self::F32(_) => dispatch!(F32, f32),
            Self::F64(_) => dispatch!(F64, f64),
        }
    }
}
