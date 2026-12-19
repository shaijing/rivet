//! Index registrations and storage dtype selection.
use super::map::{flip_map, gather_map, index_add_map, index_select_map, scatter_map};
use crate::cpu_kernels::adapter::{native_input, native_output};
use crate::cpu_kernels::storage::{HostStorage, aligned};
use crate::{Error, LayoutRef, OpParams, Result, Shape, Tensor};

fn select(input: &Tensor, index: &Tensor, shape: Shape, axis: usize) -> Result<Tensor> {
    let x = native_input(input)?;
    let i = native_input(index)?;
    native_output((
        x.storage
            .index_select(x.layout, i.storage, i.layout, axis)?,
        shape,
    ))
}

fn scatter(
    input: &Tensor,
    index: &Tensor,
    source: &Tensor,
    shape: Shape,
    dim: isize,
    add: bool,
) -> Result<Tensor> {
    let x = native_input(input)?;
    let i = native_input(index)?;
    let y = native_input(source)?;
    let axis = input.normalize_axis(dim)?;
    let output = x.storage.scatter(
        x.layout,
        (i.storage, i.layout),
        (y.storage, y.layout),
        axis,
        add,
    )?;
    native_output((output, shape))
}

cpu_kernels! { KERNELS;
    ALL => [
        IndexSelect: Structured(|[input, index], OpParams::Dim(d), shape|
            select(input, index, shape()?, input.normalize_axis(*d)?)),
        Gather: Structured(|[input, index], OpParams::Dim(d), shape| {
            let x = native_input(input)?;
            let i = native_input(index)?;
            let axis = input.normalize_axis(*d)?;
            native_output((x.storage.gather(x.layout, i.storage, i.layout, axis)?, shape()?))
        }),
        Scatter: Structured(|[input, index, source], OpParams::Dim(d), shape|
            scatter(input, index, source, shape()?, *d, false)),
        ScatterAdd: Structured(|[input, index, source], OpParams::Dim(d), shape|
            scatter(input, index, source, shape()?, *d, true)),
        IndexAdd: Structured(|[input, index, source], OpParams::Dim(d), shape| {
            let x = native_input(input)?;
            let i = native_input(index)?;
            let y = native_input(source)?;
            let axis = input.normalize_axis(*d)?;
            let output = x.storage.index_add(x.layout, i.storage, i.layout, y.storage, y.layout, axis)?;
            native_output((output, shape()?))
        }),
        SliceScatter: Structured(Forward),
        Embedding: Structured(|[input, index], OpParams::None, shape|
            select(input, index, shape()?, 0)),
        Flip: Structured(|[input], OpParams::Dims(dims), shape| {
            let x = native_input(input)?;
            let axes = dims.iter().map(|&d| input.normalize_axis(d)).collect::<Result<Vec<_>>>()?;
            native_output((x.storage.flip(x.layout, &axes)?, shape()?))
        }),
        SliceScatter0: Composite,
        Slice: Composite,
    ],
}

trait GatherScatterOps: Sized {
    fn flip(&self, layout: LayoutRef<'_>, dims: &[usize]) -> Result<Self>;
    fn gather(
        &self,
        values_layout: LayoutRef<'_>,
        indexes: &Self,
        indexes_layout: LayoutRef<'_>,
        dim: usize,
    ) -> Result<Self>;
    fn index_select(
        &self,
        values_layout: LayoutRef<'_>,
        indexes: &Self,
        indexes_layout: LayoutRef<'_>,
        dim: usize,
    ) -> Result<Self>;
    fn scatter(
        &self,
        values_layout: LayoutRef<'_>,
        indexes: (&Self, LayoutRef<'_>),
        source: (&Self, LayoutRef<'_>),
        dim: usize,
        add: bool,
    ) -> Result<Self>;
    fn index_add(
        &self,
        values_layout: LayoutRef<'_>,
        indexes: &Self,
        indexes_layout: LayoutRef<'_>,
        source: &Self,
        source_layout: LayoutRef<'_>,
        dim: usize,
    ) -> Result<Self>;
}

impl GatherScatterOps for HostStorage {
    fn flip(&self, layout: LayoutRef<'_>, dims: &[usize]) -> Result<Self> {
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

    fn gather(
        &self,
        values_layout: LayoutRef<'_>,
        indexes: &Self,
        indexes_layout: LayoutRef<'_>,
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

    fn index_select(
        &self,
        values_layout: LayoutRef<'_>,
        indexes: &Self,
        indexes_layout: LayoutRef<'_>,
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

    fn scatter(
        &self,
        values_layout: LayoutRef<'_>,
        (indexes, indexes_layout): (&Self, LayoutRef<'_>),
        (source, source_layout): (&Self, LayoutRef<'_>),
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

    fn index_add(
        &self,
        values_layout: LayoutRef<'_>,
        indexes: &Self,
        indexes_layout: LayoutRef<'_>,
        source: &Self,
        source_layout: LayoutRef<'_>,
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
}
