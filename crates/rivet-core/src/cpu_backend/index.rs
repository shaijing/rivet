use super::buffer::{AlignedBuffer, AlignedBufferBuilder};
use super::storage::{CpuStorage, aligned};
use super::utils::{BinaryElement, ValidatedValues, copy_logical};
use crate::ops::BinaryOp;
use crate::{CpuStorageRef, WithDType};
use crate::{Error, Layout, Result, StridedIndex};

fn aligned_from_iter<T, I>(iter: I) -> Result<AlignedBuffer<T>>
where
    I: ExactSizeIterator<Item = Result<T>>,
{
    let mut builder = AlignedBufferBuilder::new(iter.len())?;
    for value in iter {
        builder.write_next(value?)?;
    }
    builder.finish()
}

/// Integer values accepted by indexing operations. Negative values are
/// rejected rather than being interpreted as Python-style offsets.
pub trait IndexElement: Copy + Send + Sync + 'static {
    fn to_index(self, op: &'static str) -> Result<usize>;
}

macro_rules! impl_unsigned_index {
    ($ty:ty) => {
        impl IndexElement for $ty {
            fn to_index(self, op: &'static str) -> Result<usize> {
                usize::try_from(self).map_err(|_| Error::InvalidIndex {
                    op,
                    index: usize::MAX,
                    size: usize::MAX,
                })
            }
        }
    };
}

macro_rules! impl_signed_index {
    ($ty:ty) => {
        impl IndexElement for $ty {
            fn to_index(self, op: &'static str) -> Result<usize> {
                if self < 0 {
                    return Err(Error::NegativeIndex {
                        op,
                        value: self as i64,
                    });
                }
                usize::try_from(self as i64).map_err(|_| Error::InvalidIndex {
                    op,
                    index: usize::MAX,
                    size: usize::MAX,
                })
            }
        }
    };
}

impl_unsigned_index!(u8);
impl_unsigned_index!(u32);
impl_signed_index!(i16);
impl_signed_index!(i32);
impl_signed_index!(i64);

fn coordinates(dims: &[usize], mut linear: usize) -> Vec<usize> {
    let mut output = vec![0; dims.len()];
    for axis in (0..dims.len()).rev() {
        output[axis] = linear % dims[axis];
        linear /= dims[axis];
    }
    output
}

fn row_major_index(coordinates: &[usize], dims: &[usize]) -> Result<usize> {
    coordinates
        .iter()
        .zip(dims)
        .try_fold(0usize, |index, (&coordinate, &dim)| {
            index
                .checked_mul(dim)
                .and_then(|index| index.checked_add(coordinate))
                .ok_or(Error::StorageOutOfBounds)
        })
}

fn physical_index(layout: &Layout, coordinates: &[usize]) -> Result<usize> {
    let mut index = layout.start_offset();
    for ((&coordinate, &dim), &stride) in coordinates.iter().zip(layout.dims()).zip(layout.stride())
    {
        if coordinate >= dim {
            return Err(Error::StorageOutOfBounds);
        }
        index = index
            .checked_add(
                coordinate
                    .checked_mul(stride)
                    .ok_or(Error::StorageOutOfBounds)?,
            )
            .ok_or(Error::StorageOutOfBounds)?;
    }
    Ok(index)
}

fn read_index<I: IndexElement>(
    indexes: &ValidatedValues<'_, I>,
    indexes_layout: &Layout,
    coordinates: &[usize],
    size: usize,
    op: &'static str,
) -> Result<usize> {
    let physical = physical_index(indexes_layout, coordinates)?;
    let index = indexes.read(physical);
    let index = index.to_index(op)?;
    if index >= size {
        return Err(Error::InvalidIndex { op, index, size });
    }
    Ok(index)
}

pub(crate) fn flip_map<T: Copy>(
    values: &[T],
    layout: &Layout,
    dims: &[usize],
) -> Result<AlignedBuffer<T>> {
    let values = ValidatedValues::new(values, layout)?;
    let output_len = layout.checked_elem_count()?;
    let mut reverse = vec![false; layout.dims().len()];
    for &dim in dims {
        if dim >= reverse.len() {
            return Err(Error::InvalidDim {
                dim,
                rank: reverse.len(),
            });
        }
        reverse[dim] = !reverse[dim];
    }

    let mut output = AlignedBufferBuilder::new(output_len)?;
    if output_len == 0 {
        return output.finish();
    }

    // Copy whole forward blocks after the last reversed axis. The validated
    // layout bounds every coordinate, including each reverse starting point.
    let suffix = reverse.iter().rposition(|&r| r).map_or(0, |axis| axis + 1);
    let (split, block) = layout.contiguous_suffix(suffix);
    let mut position = vec![0; split];
    let mut offset = layout.start_offset();
    for (axis, &backwards) in reverse[..split].iter().enumerate() {
        if backwards {
            offset += (layout.dims()[axis] - 1) * layout.stride()[axis];
        }
    }
    for _ in 0..output_len / block {
        if block == 1 {
            output.write_next(values.read(offset))?;
        } else {
            output.extend_from_slice(values.block(offset, block)?)?;
        }
        // Advance in logical order, resetting completed axes in place.
        for axis in (0..split).rev() {
            let stride = layout.stride()[axis];
            let last = layout.dims()[axis] - 1;
            if position[axis] < last {
                position[axis] += 1;
                if reverse[axis] {
                    offset -= stride;
                } else {
                    offset += stride;
                }
                break;
            }
            position[axis] = 0;
            if reverse[axis] {
                offset += last * stride;
            } else {
                offset -= last * stride;
            }
        }
    }
    output.finish()
}

pub fn gather_map<T: Copy, I: IndexElement>(
    values: &[T],
    values_layout: &Layout,
    indexes: &[I],
    indexes_layout: &Layout,
    dim: usize,
) -> Result<AlignedBuffer<T>> {
    if values_layout.dims().len() != indexes_layout.dims().len()
        || dim >= values_layout.dims().len()
    {
        return Err(Error::ShapeMismatchBinary {
            lhs: values_layout.dims().to_vec(),
            rhs: indexes_layout.dims().to_vec(),
        });
    }

    let values = ValidatedValues::new(values, values_layout)?;
    let indexes = ValidatedValues::new(indexes, indexes_layout)?;
    let output_len = indexes_layout.checked_elem_count()?;

    aligned_from_iter((0..output_len).map(|linear| {
        let coordinates = coordinates(indexes_layout.dims(), linear);
        let index = read_index(
            &indexes,
            indexes_layout,
            &coordinates,
            values_layout.dims()[dim],
            "gather",
        )?;
        let mut source_coordinates = coordinates;
        source_coordinates[dim] = index;
        let physical = physical_index(values_layout, &source_coordinates)?;
        Ok(values.read(physical))
    }))
}

pub fn index_select_map<T: Copy, I: IndexElement>(
    values: &[T],
    values_layout: &Layout,
    indexes: &[I],
    indexes_layout: &Layout,
    dim: usize,
) -> Result<AlignedBuffer<T>> {
    if indexes_layout.dims().len() != 1 || dim >= values_layout.dims().len() {
        return Err(Error::InvalidRank {
            expected: 1,
            actual: indexes_layout.dims().len(),
        });
    }
    let mut output_dims = values_layout.dims().to_vec();
    output_dims[dim] = indexes_layout.dims()[0];
    let values = ValidatedValues::new(values, values_layout)?;
    let indexes = ValidatedValues::new(indexes, indexes_layout)?;
    let output_len = crate::shape::checked_element_count(&output_dims)?;
    let axis_size = values_layout.dims()[dim];
    if output_len != 0 && axis_size == 0 {
        // A nonempty result implies at least one requested index.
        let index = indexes
            .read(indexes_layout.start_offset())
            .to_index("index_select")?;
        return Err(Error::InvalidIndex {
            op: "index_select",
            index,
            size: 0,
        });
    }
    let mut output = AlignedBufferBuilder::new(output_len)?;
    if output_len == 0 {
        return output.finish();
    }
    let axis_stride = values_layout.stride()[dim];
    let (split, block_len, step) = values_layout.strided_suffix(dim + 1);
    for outer in values_layout.block_offsets(dim) {
        for position in 0..indexes_layout.dims()[0] {
            let index = read_index(
                &indexes,
                indexes_layout,
                &[position],
                axis_size,
                "index_select",
            )?;
            let base = outer + index * axis_stride;
            if split == dim + 1 {
                values.append_run(&mut output, base, block_len, step)?;
            } else {
                let offsets = StridedIndex::new(
                    &values_layout.dims()[dim + 1..split],
                    &values_layout.stride()[dim + 1..split],
                    base,
                );
                values.append_blocks(&mut output, offsets, block_len, step)?;
            }
        }
    }
    output.finish()
}

impl CpuStorage {
    pub(crate) fn flip(&self, layout: &Layout, dims: &[usize]) -> Result<Self> {
        macro_rules! dispatch {
            ($variant:ident, $ty:ty) => {
                if let Self::$variant(values) = self {
                    Ok(Self::$variant(aligned(flip_map(values, layout, dims)?)?))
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

    pub(crate) fn gather(
        &self,
        values_layout: &Layout,
        indexes: &Self,
        indexes_layout: &Layout,
        dim: usize,
    ) -> Result<Self> {
        macro_rules! dispatch_indexes {
            ($values_variant:ident, $values:expr) => {
                match indexes {
                    Self::U8(ids) => Ok(Self::$values_variant(aligned(gather_map(
                        $values,
                        values_layout,
                        ids,
                        indexes_layout,
                        dim,
                    )?)?)),
                    Self::U32(ids) => Ok(Self::$values_variant(aligned(gather_map(
                        $values,
                        values_layout,
                        ids,
                        indexes_layout,
                        dim,
                    )?)?)),
                    Self::I16(ids) => Ok(Self::$values_variant(aligned(gather_map(
                        $values,
                        values_layout,
                        ids,
                        indexes_layout,
                        dim,
                    )?)?)),
                    Self::I32(ids) => Ok(Self::$values_variant(aligned(gather_map(
                        $values,
                        values_layout,
                        ids,
                        indexes_layout,
                        dim,
                    )?)?)),
                    Self::I64(ids) => Ok(Self::$values_variant(aligned(gather_map(
                        $values,
                        values_layout,
                        ids,
                        indexes_layout,
                        dim,
                    )?)?)),
                    _ => Err(Error::UnsupportedDTypeForOp {
                        op: "gather",
                        dtype: indexes.dtype(),
                    }),
                }
            };
        }

        match self {
            Self::U8(values) => dispatch_indexes!(U8, values),
            Self::U32(values) => dispatch_indexes!(U32, values),
            Self::I16(values) => dispatch_indexes!(I16, values),
            Self::I32(values) => dispatch_indexes!(I32, values),
            Self::I64(values) => dispatch_indexes!(I64, values),
            Self::BF16(values) => dispatch_indexes!(BF16, values),
            Self::F16(values) => dispatch_indexes!(F16, values),
            Self::F32(values) => dispatch_indexes!(F32, values),
            Self::F64(values) => dispatch_indexes!(F64, values),
        }
    }

    pub(crate) fn index_select(
        &self,
        values_layout: &Layout,
        indexes: &Self,
        indexes_layout: &Layout,
        dim: usize,
    ) -> Result<Self> {
        macro_rules! dispatch_indexes {
            ($values_variant:ident, $values:expr) => {
                match indexes {
                    Self::U8(ids) => Ok(Self::$values_variant(aligned(index_select_map(
                        $values,
                        values_layout,
                        ids,
                        indexes_layout,
                        dim,
                    )?)?)),
                    Self::U32(ids) => Ok(Self::$values_variant(aligned(index_select_map(
                        $values,
                        values_layout,
                        ids,
                        indexes_layout,
                        dim,
                    )?)?)),
                    Self::I16(ids) => Ok(Self::$values_variant(aligned(index_select_map(
                        $values,
                        values_layout,
                        ids,
                        indexes_layout,
                        dim,
                    )?)?)),
                    Self::I32(ids) => Ok(Self::$values_variant(aligned(index_select_map(
                        $values,
                        values_layout,
                        ids,
                        indexes_layout,
                        dim,
                    )?)?)),
                    Self::I64(ids) => Ok(Self::$values_variant(aligned(index_select_map(
                        $values,
                        values_layout,
                        ids,
                        indexes_layout,
                        dim,
                    )?)?)),
                    _ => Err(Error::UnsupportedDTypeForOp {
                        op: "index_select",
                        dtype: indexes.dtype(),
                    }),
                }
            };
        }

        match self {
            Self::U8(values) => dispatch_indexes!(U8, values),
            Self::U32(values) => dispatch_indexes!(U32, values),
            Self::I16(values) => dispatch_indexes!(I16, values),
            Self::I32(values) => dispatch_indexes!(I32, values),
            Self::I64(values) => dispatch_indexes!(I64, values),
            Self::BF16(values) => dispatch_indexes!(BF16, values),
            Self::F16(values) => dispatch_indexes!(F16, values),
            Self::F32(values) => dispatch_indexes!(F32, values),
            Self::F64(values) => dispatch_indexes!(F64, values),
        }
    }

    pub(crate) fn scatter(
        &self,
        values_layout: &Layout,
        (indexes, indexes_layout): (&Self, &Layout),
        (source, source_layout): (&Self, &Layout),
        dim: usize,
        add: bool,
    ) -> Result<Self> {
        if self.dtype() != source.dtype() {
            return Err(Error::DTypeMismatch {
                lhs: self.dtype(),
                rhs: source.dtype(),
            });
        }
        macro_rules! dispatch_indexes {
            ($variant:ident, $values:expr, $source:expr) => {
                match indexes {
                    Self::U8(ids) => Ok(Self::$variant(aligned(scatter_map(
                        ($values.as_slice(), values_layout),
                        (ids.as_slice(), indexes_layout),
                        ($source.as_slice(), source_layout),
                        dim,
                        add,
                    )?)?)),
                    Self::U32(ids) => Ok(Self::$variant(aligned(scatter_map(
                        ($values.as_slice(), values_layout),
                        (ids.as_slice(), indexes_layout),
                        ($source.as_slice(), source_layout),
                        dim,
                        add,
                    )?)?)),
                    Self::I16(ids) => Ok(Self::$variant(aligned(scatter_map(
                        ($values.as_slice(), values_layout),
                        (ids.as_slice(), indexes_layout),
                        ($source.as_slice(), source_layout),
                        dim,
                        add,
                    )?)?)),
                    Self::I32(ids) => Ok(Self::$variant(aligned(scatter_map(
                        ($values.as_slice(), values_layout),
                        (ids.as_slice(), indexes_layout),
                        ($source.as_slice(), source_layout),
                        dim,
                        add,
                    )?)?)),
                    Self::I64(ids) => Ok(Self::$variant(aligned(scatter_map(
                        ($values.as_slice(), values_layout),
                        (ids.as_slice(), indexes_layout),
                        ($source.as_slice(), source_layout),
                        dim,
                        add,
                    )?)?)),
                    _ => Err(Error::UnsupportedDTypeForOp {
                        op: if add { "scatter_add" } else { "scatter" },
                        dtype: indexes.dtype(),
                    }),
                }
            };
        }

        match (self, source) {
            (Self::U8(values), Self::U8(source)) => dispatch_indexes!(U8, values, source),
            (Self::U32(values), Self::U32(source)) => dispatch_indexes!(U32, values, source),
            (Self::I16(values), Self::I16(source)) => dispatch_indexes!(I16, values, source),
            (Self::I32(values), Self::I32(source)) => dispatch_indexes!(I32, values, source),
            (Self::I64(values), Self::I64(source)) => dispatch_indexes!(I64, values, source),
            (Self::BF16(values), Self::BF16(source)) => dispatch_indexes!(BF16, values, source),
            (Self::F16(values), Self::F16(source)) => dispatch_indexes!(F16, values, source),
            (Self::F32(values), Self::F32(source)) => dispatch_indexes!(F32, values, source),
            (Self::F64(values), Self::F64(source)) => dispatch_indexes!(F64, values, source),
            _ => unreachable!(),
        }
    }

    pub(crate) fn index_add(
        &self,
        values_layout: &Layout,
        indexes: &Self,
        indexes_layout: &Layout,
        source: &Self,
        source_layout: &Layout,
        dim: usize,
    ) -> Result<Self> {
        if self.dtype() != source.dtype() {
            return Err(Error::DTypeMismatch {
                lhs: self.dtype(),
                rhs: source.dtype(),
            });
        }
        macro_rules! dispatch_indexes {
            ($variant:ident, $values:expr, $source:expr) => {
                match indexes {
                    Self::U8(ids) => Ok(Self::$variant(aligned(index_add_map(
                        $values,
                        values_layout,
                        ids,
                        indexes_layout,
                        $source,
                        source_layout,
                        dim,
                    )?)?)),
                    Self::U32(ids) => Ok(Self::$variant(aligned(index_add_map(
                        $values,
                        values_layout,
                        ids,
                        indexes_layout,
                        $source,
                        source_layout,
                        dim,
                    )?)?)),
                    Self::I16(ids) => Ok(Self::$variant(aligned(index_add_map(
                        $values,
                        values_layout,
                        ids,
                        indexes_layout,
                        $source,
                        source_layout,
                        dim,
                    )?)?)),
                    Self::I32(ids) => Ok(Self::$variant(aligned(index_add_map(
                        $values,
                        values_layout,
                        ids,
                        indexes_layout,
                        $source,
                        source_layout,
                        dim,
                    )?)?)),
                    Self::I64(ids) => Ok(Self::$variant(aligned(index_add_map(
                        $values,
                        values_layout,
                        ids,
                        indexes_layout,
                        $source,
                        source_layout,
                        dim,
                    )?)?)),
                    _ => Err(Error::UnsupportedDTypeForOp {
                        op: "index_add",
                        dtype: indexes.dtype(),
                    }),
                }
            };
        }

        match (self, source) {
            (Self::U8(values), Self::U8(source)) => dispatch_indexes!(U8, values, source),
            (Self::U32(values), Self::U32(source)) => dispatch_indexes!(U32, values, source),
            (Self::I16(values), Self::I16(source)) => dispatch_indexes!(I16, values, source),
            (Self::I32(values), Self::I32(source)) => dispatch_indexes!(I32, values, source),
            (Self::I64(values), Self::I64(source)) => dispatch_indexes!(I64, values, source),
            (Self::BF16(values), Self::BF16(source)) => dispatch_indexes!(BF16, values, source),
            (Self::F16(values), Self::F16(source)) => dispatch_indexes!(F16, values, source),
            (Self::F32(values), Self::F32(source)) => dispatch_indexes!(F32, values, source),
            (Self::F64(values), Self::F64(source)) => dispatch_indexes!(F64, values, source),
            _ => unreachable!(),
        }
    }

    pub(crate) fn copy_logical(&self, layout: &Layout) -> Result<Self> {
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

fn scatter_map<T: Copy + BinaryElement, I: IndexElement>(
    (values, values_layout): (&[T], &Layout),
    (indexes, indexes_layout): (&[I], &Layout),
    (source, source_layout): (&[T], &Layout),
    dim: usize,
    add: bool,
) -> Result<AlignedBuffer<T>> {
    if indexes_layout.dims() != source_layout.dims()
        || values_layout.dims().len() != source_layout.dims().len()
        || dim >= values_layout.dims().len()
    {
        return Err(Error::ShapeMismatchBinary {
            lhs: values_layout.dims().to_vec(),
            rhs: source_layout.dims().to_vec(),
        });
    }
    let indexes = ValidatedValues::new(indexes, indexes_layout)?;
    let source = ValidatedValues::new(source, source_layout)?;
    let mut output = copy_logical(values, values_layout)?;
    let source_len = source_layout.checked_elem_count()?;
    for linear in 0..source_len {
        let coordinates = coordinates(source_layout.dims(), linear);
        let index = read_index(
            &indexes,
            indexes_layout,
            &coordinates,
            values_layout.dims()[dim],
            if add { "scatter_add" } else { "scatter" },
        )?;
        let source_physical = physical_index(source_layout, &coordinates)?;
        let mut target_coordinates = coordinates;
        target_coordinates[dim] = index;
        let target = row_major_index(&target_coordinates, values_layout.dims())?;
        let source_value = source.read(source_physical);
        if add {
            output.as_mut_slice()[target] =
                T::apply(BinaryOp::Add, output.as_slice()[target], source_value)?;
        } else {
            output.as_mut_slice()[target] = source_value;
        }
    }
    Ok(output)
}

pub fn index_add_map<T: Copy + BinaryElement, I: IndexElement>(
    values: &[T],
    values_layout: &Layout,
    indexes: &[I],
    indexes_layout: &Layout,
    source: &[T],
    source_layout: &Layout,
    dim: usize,
) -> Result<AlignedBuffer<T>> {
    if indexes_layout.dims().len() != 1
        || dim >= values_layout.dims().len()
        || values_layout.dims().len() != source_layout.dims().len()
        || source_layout.dims()[dim] != indexes_layout.dims()[0]
        || (0..values_layout.dims().len())
            .any(|axis| axis != dim && values_layout.dims()[axis] != source_layout.dims()[axis])
    {
        return Err(Error::ShapeMismatchBinary {
            lhs: values_layout.dims().to_vec(),
            rhs: source_layout.dims().to_vec(),
        });
    }
    let indexes = ValidatedValues::new(indexes, indexes_layout)?;
    let source = ValidatedValues::new(source, source_layout)?;
    let mut output = copy_logical(values, values_layout)?;
    let source_len = source_layout.checked_elem_count()?;
    for linear in 0..source_len {
        let coordinates = coordinates(source_layout.dims(), linear);
        let index = read_index(
            &indexes,
            indexes_layout,
            &[coordinates[dim]],
            values_layout.dims()[dim],
            "index_add",
        )?;
        let source_physical = physical_index(source_layout, &coordinates)?;
        let mut target_coordinates = coordinates;
        target_coordinates[dim] = index;
        let target = row_major_index(&target_coordinates, values_layout.dims())?;
        let source_value = source.read(source_physical);
        output.as_mut_slice()[target] =
            T::apply(BinaryOp::Add, output.as_slice()[target], source_value)?;
    }
    Ok(output)
}

// Checked offsets for functional indexing.
/// Read integer coordinates exactly, including large signed labels.
pub(crate) fn coordinate(values: CpuStorageRef<'_>, offset: usize) -> Result<i64> {
    macro_rules! read {
        ($v:expr) => {
            $v.get(offset)
                .copied()
                .map(i64::from)
                .ok_or(Error::StorageOutOfBounds)
        };
    }
    match values {
        CpuStorageRef::U8(v) => read!(v),
        CpuStorageRef::U32(v) => read!(v),
        CpuStorageRef::I16(v) => read!(v),
        CpuStorageRef::I32(v) => read!(v),
        CpuStorageRef::I64(v) => read!(v),
        _ => Err(Error::UnsupportedDTypeForOp {
            op: "index",
            dtype: values.dtype(),
        }),
    }
}

macro_rules! dispatch {
    ($storage:expr, |$values:ident| $body:expr) => {
        match $storage.as_ref() {
            CpuStorageRef::U8($values) => $body,
            CpuStorageRef::U32($values) => $body,
            CpuStorageRef::I16($values) => $body,
            CpuStorageRef::I32($values) => $body,
            CpuStorageRef::I64($values) => $body,
            CpuStorageRef::BF16($values) => $body,
            CpuStorageRef::F16($values) => $body,
            CpuStorageRef::F32($values) => $body,
            CpuStorageRef::F64($values) => $body,
        }
    };
}

pub(crate) fn select(
    source: &CpuStorage,
    offsets: impl ExactSizeIterator<Item = Result<usize>>,
) -> Result<CpuStorage> {
    fn gather<T: WithDType>(
        data: &[T],
        offsets: impl ExactSizeIterator<Item = Result<usize>>,
    ) -> Result<CpuStorage> {
        T::try_into_cpu_storage_iter(
            offsets.map(|offset| data.get(offset?).copied().ok_or(Error::StorageOutOfBounds)),
        )
    }
    dispatch!(source, |values| gather(values, offsets))
}

/// The destination offsets address a compact logical copy. Aliased and
/// overlapping input layouts remain read-only throughout the operation.
pub(crate) fn update(
    target: &CpuStorage,
    layout: &Layout,
    offsets: impl Iterator<Item = Result<usize>>,
    source: &CpuStorage,
    source_layout: &Layout,
    add: bool,
) -> Result<CpuStorage> {
    fn write<T: crate::dtype::IntoCpuStorageBuffer + BinaryElement>(
        values: &[T],
        layout: &Layout,
        offsets: impl Iterator<Item = Result<usize>>,
        source: &CpuStorage,
        source_layout: &Layout,
        add: bool,
    ) -> Result<CpuStorage> {
        let source = T::cpu_storage_as_slice(source)?;
        let mut output = copy_logical(values, layout)?;
        for (target, src) in offsets.zip(source_layout.strided_index()) {
            let dst = output
                .as_mut_slice()
                .get_mut(target?)
                .ok_or(Error::StorageOutOfBounds)?;
            let value = *source.get(src).ok_or(Error::StorageOutOfBounds)?;
            *dst = if add {
                T::apply(BinaryOp::Add, *dst, value)?
            } else {
                value
            };
        }
        Ok(T::into_cpu_storage_buffer(output))
    }
    dispatch!(target, |values| write(
        values,
        layout,
        offsets,
        source,
        source_layout,
        add
    ))
}
