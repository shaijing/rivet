use super::buffer::AlignedBufferBuilder;
use super::storage::{CpuStorage, aligned};
use super::utils::{
    ValidatedValues, arg_reduce_map, binary_map, binary_scalar_map, cat_map, cmp_map,
    cmp_scalar_map, mean_all_map, mean_map, reduce_all_map, reduce_map, unary_map, var_map,
    where_map,
};
use crate::OpParams;
use crate::backend::native::CpuElement;
use crate::tensor::ops::with_op_scalar;
use crate::tensor::ops::{BinaryOp, CmpOp, ReduceOp, UnaryOp};
use crate::{DType, Error, Layout, Result, Shape};

cpu_kernels! { KERNELS;
    ALL => [
        Cat: Join(crate::backend::native::dispatch::join),
        Stack: Join(crate::backend::native::dispatch::join),
        WhereCond: Point(|[(x, l), (y, r), (z, s)], OpParams::None|
            CpuStorage::where_cond(x, l, y, r, z, s)),
        Minimum: Point(|[(x, l), (y, r)], OpParams::None| x.binary(l, y, r, BinaryOp::Minimum)),
        Maximum: Point(|[(x, l), (y, r)], OpParams::None| x.binary(l, y, r, BinaryOp::Maximum)),
        Add: Point(|[(x, l), (y, r)], OpParams::None| x.binary(l, y, r, BinaryOp::Add)),
        Sub: Point(|[(x, l), (y, r)], OpParams::None| x.binary(l, y, r, BinaryOp::Sub)),
        Mul: Point(|[(x, l), (y, r)], OpParams::None| x.binary(l, y, r, BinaryOp::Mul)),
        Div: Point(|[(x, l), (y, r)], OpParams::None| x.binary(l, y, r, BinaryOp::Div)),
        Neg: Point(|[(x, l)], OpParams::None| x.unary(l, UnaryOp::Neg)),
        Abs: Point(|[(x, l)], OpParams::None| x.unary(l, UnaryOp::Abs)),
        Eq: Point(|[(x, l), (y, r)], OpParams::None| x.cmp(l, y, r, CmpOp::Eq)),
        Ne: Point(|[(x, l), (y, r)], OpParams::None| x.cmp(l, y, r, CmpOp::Ne)),
        Lt: Point(|[(x, l), (y, r)], OpParams::None| x.cmp(l, y, r, CmpOp::Lt)),
        Le: Point(|[(x, l), (y, r)], OpParams::None| x.cmp(l, y, r, CmpOp::Le)),
        Gt: Point(|[(x, l), (y, r)], OpParams::None| x.cmp(l, y, r, CmpOp::Gt)),
        Ge: Point(|[(x, l), (y, r)], OpParams::None| x.cmp(l, y, r, CmpOp::Ge)),
        AddScalar: Point(|[(x, l)], OpParams::Scalar(s)|
            with_op_scalar!(*s, |v| x.binary_scalar(l, v, BinaryOp::Add))),
        SubScalar: Point(|[(x, l)], OpParams::Scalar(s)|
            with_op_scalar!(*s, |v| x.binary_scalar(l, v, BinaryOp::Sub))),
        MulScalar: Point(|[(x, l)], OpParams::Scalar(s)|
            with_op_scalar!(*s, |v| x.binary_scalar(l, v, BinaryOp::Mul))),
        DivScalar: Point(|[(x, l)], OpParams::Scalar(s)|
            with_op_scalar!(*s, |v| x.binary_scalar(l, v, BinaryOp::Div))),
        MinimumScalar: Point(|[(x, l)], OpParams::Scalar(s)|
            with_op_scalar!(*s, |v| x.binary_scalar(l, v, BinaryOp::Minimum))),
        MaximumScalar: Point(|[(x, l)], OpParams::Scalar(s)|
            with_op_scalar!(*s, |v| x.binary_scalar(l, v, BinaryOp::Maximum))),
        EqScalar: Point(|[(x, l)], OpParams::Scalar(s)|
            with_op_scalar!(*s, |v| x.cmp_scalar(l, v, CmpOp::Eq))),
        NeScalar: Point(|[(x, l)], OpParams::Scalar(s)|
            with_op_scalar!(*s, |v| x.cmp_scalar(l, v, CmpOp::Ne))),
        LtScalar: Point(|[(x, l)], OpParams::Scalar(s)|
            with_op_scalar!(*s, |v| x.cmp_scalar(l, v, CmpOp::Lt))),
        LeScalar: Point(|[(x, l)], OpParams::Scalar(s)|
            with_op_scalar!(*s, |v| x.cmp_scalar(l, v, CmpOp::Le))),
        GtScalar: Point(|[(x, l)], OpParams::Scalar(s)|
            with_op_scalar!(*s, |v| x.cmp_scalar(l, v, CmpOp::Gt))),
        GeScalar: Point(|[(x, l)], OpParams::Scalar(s)|
            with_op_scalar!(*s, |v| x.cmp_scalar(l, v, CmpOp::Ge))),
    ],
}

impl CpuStorage {
    pub(crate) fn binary(
        &self,
        lhs_layout: &Layout,
        rhs: &Self,
        rhs_layout: &Layout,
        op: BinaryOp,
    ) -> Result<Self> {
        macro_rules! dispatch {
            ($variant:ident, $ty:ty) => {
                match (self, rhs) {
                    (Self::$variant(lhs), Self::$variant(rhs)) => Ok(Self::$variant(aligned(
                        binary_map(lhs, lhs_layout, rhs, rhs_layout, op)?,
                    )?)),
                    _ => Err(Error::DTypeMismatch {
                        lhs: self.dtype(),
                        rhs: rhs.dtype(),
                    }),
                }
            };
        }

        match self.dtype() {
            DType::U8 => dispatch!(U8, u8),
            DType::U32 => dispatch!(U32, u32),
            DType::I16 => dispatch!(I16, i16),
            DType::I32 => dispatch!(I32, i32),
            DType::I64 => dispatch!(I64, i64),
            DType::BF16 => dispatch!(BF16, bf16),
            DType::F16 => dispatch!(F16, f16),
            DType::F32 => dispatch!(F32, f32),
            DType::F64 => dispatch!(F64, f64),
        }
    }

    pub(crate) fn binary_scalar<T: CpuElement>(
        &self,
        layout: &Layout,
        scalar: T,
        op: BinaryOp,
    ) -> Result<Self> {
        let scalar = T::into_cpu_storage(vec![scalar])?;
        macro_rules! dispatch {
            ($variant:ident, $ty:ty) => {
                match (self, scalar) {
                    (Self::$variant(values), Self::$variant(scalar)) => Ok(Self::$variant(
                        aligned(binary_scalar_map(values, layout, scalar.as_slice()[0], op)?)?,
                    )),
                    _ => Err(Error::DTypeMismatch {
                        lhs: self.dtype(),
                        rhs: T::DTYPE,
                    }),
                }
            };
        }

        match self.dtype() {
            DType::U8 => dispatch!(U8, u8),
            DType::U32 => dispatch!(U32, u32),
            DType::I16 => dispatch!(I16, i16),
            DType::I32 => dispatch!(I32, i32),
            DType::I64 => dispatch!(I64, i64),
            DType::BF16 => dispatch!(BF16, bf16),
            DType::F16 => dispatch!(F16, f16),
            DType::F32 => dispatch!(F32, f32),
            DType::F64 => dispatch!(F64, f64),
        }
    }

    pub(crate) fn cmp(
        &self,
        lhs_layout: &Layout,
        rhs: &Self,
        rhs_layout: &Layout,
        op: CmpOp,
    ) -> Result<Self> {
        macro_rules! dispatch {
            ($variant:ident, $ty:ty) => {
                match (self, rhs) {
                    (Self::$variant(lhs), Self::$variant(rhs)) => Ok(Self::U8(aligned(cmp_map(
                        lhs, lhs_layout, rhs, rhs_layout, op,
                    )?)?)),
                    _ => Err(Error::DTypeMismatch {
                        lhs: self.dtype(),
                        rhs: rhs.dtype(),
                    }),
                }
            };
        }

        match self.dtype() {
            DType::U8 => dispatch!(U8, u8),
            DType::U32 => dispatch!(U32, u32),
            DType::I16 => dispatch!(I16, i16),
            DType::I32 => dispatch!(I32, i32),
            DType::I64 => dispatch!(I64, i64),
            DType::BF16 => dispatch!(BF16, bf16),
            DType::F16 => dispatch!(F16, f16),
            DType::F32 => dispatch!(F32, f32),
            DType::F64 => dispatch!(F64, f64),
        }
    }

    pub(crate) fn cmp_scalar<T: CpuElement>(
        &self,
        layout: &Layout,
        scalar: T,
        op: CmpOp,
    ) -> Result<Self> {
        let scalar = T::into_cpu_storage(vec![scalar])?;
        macro_rules! dispatch {
            ($variant:ident, $ty:ty) => {
                match (self, scalar) {
                    (Self::$variant(values), Self::$variant(scalar)) => Ok(Self::U8(aligned(
                        cmp_scalar_map(values, layout, scalar.as_slice()[0], op)?,
                    )?)),
                    _ => Err(Error::DTypeMismatch {
                        lhs: self.dtype(),
                        rhs: T::DTYPE,
                    }),
                }
            };
        }

        match self.dtype() {
            DType::U8 => dispatch!(U8, u8),
            DType::U32 => dispatch!(U32, u32),
            DType::I16 => dispatch!(I16, i16),
            DType::I32 => dispatch!(I32, i32),
            DType::I64 => dispatch!(I64, i64),
            DType::BF16 => dispatch!(BF16, bf16),
            DType::F16 => dispatch!(F16, f16),
            DType::F32 => dispatch!(F32, f32),
            DType::F64 => dispatch!(F64, f64),
        }
    }

    pub(crate) fn where_cond(
        condition: &Self,
        condition_layout: &Layout,
        on_true: &Self,
        true_layout: &Layout,
        on_false: &Self,
        false_layout: &Layout,
    ) -> Result<Self> {
        let Self::U8(condition) = condition else {
            return Err(Error::UnexpectedDType {
                expected: DType::U8,
                actual: condition.dtype(),
            });
        };

        macro_rules! dispatch {
            ($variant:ident, $ty:ty) => {
                match (on_true, on_false) {
                    (Self::$variant(on_true), Self::$variant(on_false)) => {
                        Ok(Self::$variant(aligned(where_map(
                            condition,
                            condition_layout,
                            on_true,
                            true_layout,
                            on_false,
                            false_layout,
                        )?)?))
                    }
                    _ => Err(Error::DTypeMismatch {
                        lhs: on_true.dtype(),
                        rhs: on_false.dtype(),
                    }),
                }
            };
        }

        match on_true.dtype() {
            DType::U8 => dispatch!(U8, u8),
            DType::U32 => dispatch!(U32, u32),
            DType::I16 => dispatch!(I16, i16),
            DType::I32 => dispatch!(I32, i32),
            DType::I64 => dispatch!(I64, i64),
            DType::BF16 => dispatch!(BF16, bf16),
            DType::F16 => dispatch!(F16, f16),
            DType::F32 => dispatch!(F32, f32),
            DType::F64 => dispatch!(F64, f64),
        }
    }

    pub(crate) fn reduce_dim(
        &self,
        layout: &Layout,
        dim: usize,
        keepdim: bool,
        op: ReduceOp,
    ) -> Result<Self> {
        macro_rules! dispatch {
            ($variant:ident, $ty:ty) => {
                if let Self::$variant(values) = self {
                    match op {
                        ReduceOp::ArgMin | ReduceOp::ArgMax => Ok(Self::I64(aligned(
                            arg_reduce_map(values, layout, dim, keepdim, op)?,
                        )?)),
                        ReduceOp::Sum | ReduceOp::Min | ReduceOp::Max => Ok(Self::$variant(
                            aligned(reduce_map(values, layout, dim, keepdim, op)?)?,
                        )),
                    }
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

    pub(crate) fn reduce_all(&self, layout: &Layout, op: ReduceOp) -> Result<Self> {
        macro_rules! dispatch {
            ($variant:ident, $ty:ty) => {
                if let Self::$variant(values) = self {
                    Ok(Self::$variant(aligned(reduce_all_map(
                        values, layout, op,
                    )?)?))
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

    pub(crate) fn mean_dim(&self, layout: &Layout, dim: usize, keepdim: bool) -> Result<Self> {
        macro_rules! dispatch {
            ($variant:ident, $ty:ty) => {
                if let Self::$variant(values) = self {
                    Ok(Self::$variant(aligned(mean_map(
                        values, layout, dim, keepdim,
                    )?)?))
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

    pub(crate) fn mean_all(&self, layout: &Layout) -> Result<Self> {
        macro_rules! dispatch {
            ($variant:ident, $ty:ty) => {
                if let Self::$variant(values) = self {
                    Ok(Self::$variant(aligned(mean_all_map(values, layout)?)?))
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

    pub(crate) fn var_dim(&self, layout: &Layout, dim: usize, keepdim: bool) -> Result<Self> {
        macro_rules! dispatch {
            ($variant:ident, $ty:ty) => {
                if let Self::$variant(values) = self {
                    Ok(Self::$variant(aligned(var_map(
                        values, layout, dim, keepdim,
                    )?)?))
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

    pub(crate) fn unary(&self, layout: &Layout, op: UnaryOp) -> Result<Self> {
        macro_rules! dispatch {
            ($variant:ident, $ty:ty) => {
                if let Self::$variant(values) = self {
                    Ok(Self::$variant(aligned(unary_map(values, layout, op)?)?))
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

    // Both joins append whole logical runs at axis zero. Only interleaved
    // runs need a temporary list of typed inputs for the repeated passes.
    pub(crate) fn join<'a>(
        &self,
        inputs: impl ExactSizeIterator<Item = crate::backend::native::CpuInput<'a>>,
        output_shape: &Shape,
        dim: usize,
    ) -> Result<Self> {
        macro_rules! dispatch {
            ($variant:ident,$ty:ty) => {{
                let mut builder = AlignedBufferBuilder::new(output_shape.checked_elem_count()?)?;
                let mut typed = inputs.map(|input| {
                    let Self::$variant(values) = input.storage else {
                        return Err(Error::DTypeMismatch {
                            lhs: self.dtype(),
                            rhs: input.storage.dtype(),
                        });
                    };
                    Ok((values.as_slice(), input.layout))
                });
                if dim == 0 {
                    typed.try_for_each(|pair| {
                        let (values, layout) = pair?;
                        ValidatedValues::new(values, layout)?.append_layout(&mut builder, layout)
                    })?;
                } else {
                    let typed = typed.collect::<Result<Vec<_>>>()?;
                    cat_map(&typed, output_shape.dims(), dim, &mut builder)?;
                }
                Ok(Self::$variant(builder.finish()?))
            }};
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
