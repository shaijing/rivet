use super::buffer::AlignedBufferBuilder;
use super::storage::{CpuStorage, aligned};
use super::utils::map_single;
use super::utils::{
    ValidatedValues, arg_reduce_map, binary_map, binary_scalar_map, cat_map, cmp_map,
    cmp_scalar_map, mean_all_map, mean_map, reduce_all_map, reduce_map, unary_map, var_map,
    where_map,
};
use crate::ops::ElementwiseOp;
use crate::ops::{BinaryOp, CmpOp, ReduceOp, UnaryOp};
use crate::{DType, Error, Layout, Result, Shape, WithDType};
use half::{bf16, f16};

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

    pub(crate) fn binary_scalar<T: WithDType>(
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

    pub(crate) fn cmp_scalar<T: WithDType>(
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

    pub(crate) fn cat(
        inputs: &[(&Self, &Layout)],
        output_shape: &Shape,
        dim: usize,
    ) -> Result<Self> {
        if inputs.is_empty() {
            return Err(Error::EmptyTensorList);
        }

        macro_rules! dispatch {
            ($variant:ident, $ty:ty) => {{
                let mut typed = Vec::with_capacity(inputs.len());
                for (storage, layout) in inputs {
                    match storage {
                        Self::$variant(values) => typed.push((values.as_slice(), *layout)),
                        _ => {
                            return Err(Error::DTypeMismatch {
                                lhs: inputs[0].0.dtype(),
                                rhs: storage.dtype(),
                            });
                        }
                    }
                }
                let mut builder = AlignedBufferBuilder::new(output_shape.checked_elem_count()?)?;
                cat_map(&typed, output_shape.dims(), dim, &mut builder)?;
                Ok(Self::$variant(builder.finish()?))
            }};
        }

        match inputs[0].0 {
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

    pub(crate) fn stack_dim0(inputs: &[(&Self, &Layout)], output_shape: &Shape) -> Result<Self> {
        if inputs.is_empty() {
            return Err(Error::EmptyTensorList);
        }

        macro_rules! dispatch {
            ($variant:ident, $ty:ty) => {{
                let mut builder = AlignedBufferBuilder::new(output_shape.checked_elem_count()?)?;
                for (storage, layout) in inputs {
                    let Self::$variant(values) = storage else {
                        return Err(Error::DTypeMismatch {
                            lhs: inputs[0].0.dtype(),
                            rhs: storage.dtype(),
                        });
                    };
                    let values = ValidatedValues::new(values.as_slice(), layout)?;
                    values.append_layout(&mut builder, layout)?;
                }
                Ok(Self::$variant(builder.finish()?))
            }};
        }

        match inputs[0].0 {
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

// Unary math dispatch. Half formats compute in f32 and round on store.
fn round_integer(value: i128, scale: i128) -> i128 {
    let quotient = value / scale;
    let twice = 2 * (value % scale).abs();
    let adjust = twice > scale || (twice == scale && quotient % 2 != 0);
    (quotient + if adjust { value.signum() } else { 0 }) * scale
}

impl CpuStorage {
    pub(crate) fn elementwise(&self, layout: &Layout, op: ElementwiseOp) -> Result<Self> {
        use ElementwiseOp::*;
        // Every supported integer fits in 19 decimal digits. A coarser
        // rounding unit than 10^19 always produces zero.
        macro_rules! integer {
            ($variant:ident, $v:expr, $ty:ty) => {{
                let data = match op {
                    Sign => map_single($v, layout, |x| Ok(i128::from(x).signum() as $ty))?,
                    RoundTo(d) if d < 0 => {
                        let scale = 10i128.pow(d.unsigned_abs().min(20));
                        map_single($v, layout, |x| {
                            <$ty>::try_from(round_integer(i128::from(x), scale)).map_err(|_| {
                                Error::RoundingOverflow {
                                    dtype: DType::$variant,
                                }
                            })
                        })?
                    }
                    Floor | Ceil | Trunc | RoundTo(_) => return self.copy_logical(layout),
                    _ => {
                        return Err(Error::UnsupportedDTypeForOp {
                            op: op.name(),
                            dtype: self.dtype(),
                        });
                    }
                };
                Self::$variant(data)
            }};
        }
        macro_rules! float {
            ($variant:ident, $v:expr, $ty:ty, $load:expr, $store:expr) => {{
                let scale = if let RoundTo(d) = op {
                    if d.unsigned_abs() > <$ty>::MAX_10_EXP as u32 {
                        return Err(Error::InvalidDecimals {
                            decimals: d,
                            dtype: DType::$variant,
                        });
                    }
                    (10.0 as $ty).powi(d.abs())
                } else {
                    1.0
                };
                Self::$variant(map_single($v, layout, |value| {
                    let x: $ty = $load(value);
                    let y = match op {
                        Exp => x.exp(),
                        Log => x.ln(),
                        Log1p => x.ln_1p(),
                        Expm1 => x.exp_m1(),
                        Sqrt => x.sqrt(),
                        Recip => x.recip(),
                        Rsqrt => x.sqrt().recip(),
                        Floor => x.floor(),
                        Ceil => x.ceil(),
                        Trunc => x.trunc(),
                        Sign if x == 0.0 || x.is_nan() => x,
                        Sign => x.signum(),
                        RoundTo(0) => x.round_ties_even(),
                        RoundTo(d) if d < 0 => (x / scale).round_ties_even() * scale,
                        RoundTo(_) => {
                            let scaled = x * scale;
                            if scaled.is_finite() {
                                scaled.round_ties_even() / scale
                            } else {
                                x
                            }
                        }
                    };
                    Ok($store(y))
                })?)
            }};
        }
        Ok(match self {
            Self::U8(v) => integer!(U8, v, u8),
            Self::U32(v) => integer!(U32, v, u32),
            Self::I16(v) => integer!(I16, v, i16),
            Self::I32(v) => integer!(I32, v, i32),
            Self::I64(v) => integer!(I64, v, i64),
            Self::F16(v) => float!(F16, v, f32, f16::to_f32, f16::from_f32),
            Self::BF16(v) => float!(BF16, v, f32, bf16::to_f32, bf16::from_f32),
            Self::F32(v) => float!(F32, v, f32, f32::from, f32::from),
            Self::F64(v) => float!(F64, v, f64, f64::from, f64::from),
        })
    }
}
