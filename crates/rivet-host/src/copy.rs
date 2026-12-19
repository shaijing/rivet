use half::{bf16, f16};

use crate::{
    AlignedBuffer, AlignedBufferBuilder, Error, HostBuffer, Result, StridedBufferRef,
    StridedLayoutRef as LayoutRef,
};

fn checked_slice<T>(data: &[T], start: usize, end: usize) -> Result<&[T]> {
    data.get(start..end).ok_or(Error::StorageOutOfBounds)
}

impl<T: Copy> StridedBufferRef<'_, T> {
    pub fn read(&self, index: usize) -> T {
        self.storage()[index]
    }
    fn block(&self, start: usize, len: usize) -> Result<&[T]> {
        self.storage()
            .get(start..start.checked_add(len).ok_or(Error::StorageOutOfBounds)?)
            .ok_or(Error::StorageOutOfBounds)
    }
    #[inline]
    pub fn append_run(
        &self,
        output: &mut AlignedBufferBuilder<T>,
        start: usize,
        len: usize,
        step: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        if (len - 1)
            .checked_mul(step)
            .and_then(|v| v.checked_add(start))
            .is_none_or(|i| i >= self.storage().len())
        {
            return Err(Error::StorageOutOfBounds);
        }
        match step {
            1 => output.extend_from_slice(self.block(start, len)?),
            0 => output.extend_repeated(self.read(start), len),
            _ => output.extend_exact((0..len).map(|i| self.read(start + i * step))),
        }
    }

    /// Append a sequence of runs in logical order. Offsets must
    /// come from the validated layout, possibly restricted to a subview.
    fn append_blocks(
        &self,
        output: &mut AlignedBufferBuilder<T>,
        starts: impl ExactSizeIterator<Item = usize>,
        len: usize,
        step: usize,
    ) -> Result<()> {
        if len == 1 {
            output.extend_exact(starts.map(|offset| self.read(offset)))
        } else {
            for start in starts {
                self.append_run(output, start, len, step)?;
            }
            Ok(())
        }
    }

    pub fn append_to(&self, output: &mut AlignedBufferBuilder<T>) -> Result<()> {
        let layout = self.layout();
        if layout.checked_elem_count()? == 0 {
            return Ok(());
        }
        let (split, len, step) = layout.strided_suffix(0);
        self.append_blocks(output, layout.block_offsets(split), len, step)
    }
}

pub fn copy_logical<T: Copy>(values: &[T], layout: LayoutRef<'_>) -> Result<AlignedBuffer<T>> {
    if let Some((start, end)) = layout.contiguous_offsets() {
        return AlignedBuffer::from_slice(checked_slice(values, start, end)?);
    }
    let values = StridedBufferRef::new(values, layout)?;
    let mut output = AlignedBufferBuilder::new(layout.checked_elem_count()?)?;
    values.append_to(&mut output)?;
    output.finish()
}

impl HostBuffer {
    pub fn copy_logical<'a>(&self, layout: impl Into<LayoutRef<'a>>) -> Result<Self> {
        self.view().copy_logical(layout)
    }
}

impl crate::BufferView<'_> {
    /// Pack only the logical elements of a borrowed allocation.
    pub fn copy_logical<'a>(self, layout: impl Into<LayoutRef<'a>>) -> Result<HostBuffer> {
        let layout = layout.into();
        macro_rules! dispatch {
            ($variant:ident, $ty:ty) => {{
                let values = self.as_slice::<$ty>()?;
                Ok(HostBuffer::from(copy_logical(values, layout)?))
            }};
        }

        match self.dtype() {
            crate::DType::U8 => dispatch!(U8, u8),
            crate::DType::U32 => dispatch!(U32, u32),
            crate::DType::I16 => dispatch!(I16, i16),
            crate::DType::I32 => dispatch!(I32, i32),
            crate::DType::I64 => dispatch!(I64, i64),
            crate::DType::BF16 => dispatch!(BF16, bf16),
            crate::DType::F16 => dispatch!(F16, f16),
            crate::DType::F32 => dispatch!(F32, f32),
            crate::DType::F64 => dispatch!(F64, f64),
        }
    }
}
