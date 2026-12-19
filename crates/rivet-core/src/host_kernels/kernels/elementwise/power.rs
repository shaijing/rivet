//! Affine transforms, ELU and exponentiation.
use crate::host_kernels::AlignedBuffer;
use crate::host_kernels::kernels::float::FloatElement;
use crate::host_kernels::storage::aligned_try_iter;
use crate::host_kernels::storage::{HostStorage, aligned};
use crate::tensor::ValidatedValues;
use crate::{Error, LayoutRef, Result};
use half::{bf16, f16};

pub(super) trait PowerOps: Sized {
    fn affine(&self, layout: LayoutRef<'_>, mul: f64, add: f64) -> Result<Self>;
    fn elu(&self, layout: LayoutRef<'_>, alpha: f64) -> Result<Self>;
    fn powf(&self, layout: LayoutRef<'_>, exponent: f64) -> Result<Self>;
    fn pow(&self, lhs_layout: LayoutRef<'_>, rhs: &Self, rhs_layout: LayoutRef<'_>)
    -> Result<Self>;
}

impl PowerOps for HostStorage {
    fn affine(&self, layout: LayoutRef<'_>, mul: f64, add: f64) -> Result<Self> {
        macro_rules! dispatch {
            ($variant:ident, $ty:ty, $convert:expr) => {
                if let Self::$variant(values) = self {
                    Ok(Self::$variant(aligned(affine_map(
                        values, layout, $convert,
                    )?)?))
                } else {
                    unreachable!()
                }
            };
        }

        match self {
            Self::U8(_) => dispatch!(U8, u8, |value: u8| {
                value.wrapping_mul(mul as u8).wrapping_add(add as u8)
            }),
            Self::U32(_) => dispatch!(U32, u32, |value: u32| {
                value.wrapping_mul(mul as u32).wrapping_add(add as u32)
            }),
            Self::I16(_) => dispatch!(I16, i16, |value: i16| {
                value.wrapping_mul(mul as i16).wrapping_add(add as i16)
            }),
            Self::I32(_) => dispatch!(I32, i32, |value: i32| {
                value.wrapping_mul(mul as i32).wrapping_add(add as i32)
            }),
            Self::I64(_) => dispatch!(I64, i64, |value: i64| {
                value.wrapping_mul(mul as i64).wrapping_add(add as i64)
            }),
            Self::BF16(_) => dispatch!(BF16, bf16, |value: bf16| {
                value * bf16::from_f64(mul) + bf16::from_f64(add)
            }),
            Self::F16(_) => dispatch!(F16, f16, |value: f16| {
                value * f16::from_f64(mul) + f16::from_f64(add)
            }),
            Self::F32(_) => dispatch!(F32, f32, |value: f32| { value * mul as f32 + add as f32 }),
            Self::F64(_) => dispatch!(F64, f64, |value: f64| value * mul + add),
        }
    }

    fn elu(&self, layout: LayoutRef<'_>, alpha: f64) -> Result<Self> {
        macro_rules! dispatch {
            ($variant:ident, $ty:ty) => {
                if let Self::$variant(values) = self {
                    Ok(Self::$variant(aligned(elu_map(values, layout, alpha)?)?))
                } else {
                    unreachable!()
                }
            };
        }

        match self {
            Self::BF16(_) => dispatch!(BF16, bf16),
            Self::F16(_) => dispatch!(F16, f16),
            Self::F32(_) => dispatch!(F32, f32),
            Self::F64(_) => dispatch!(F64, f64),
            _ => Err(Error::UnsupportedDTypeForOp {
                op: "elu",
                dtype: self.dtype(),
            }),
        }
    }

    fn powf(&self, layout: LayoutRef<'_>, exponent: f64) -> Result<Self> {
        macro_rules! dispatch {
            ($variant:ident, $ty:ty) => {
                if let Self::$variant(values) = self {
                    Ok(Self::$variant(aligned(powf_map(
                        values, layout, exponent,
                    )?)?))
                } else {
                    unreachable!()
                }
            };
        }

        match self {
            Self::BF16(_) => dispatch!(BF16, bf16),
            Self::F16(_) => dispatch!(F16, f16),
            Self::F32(_) => dispatch!(F32, f32),
            Self::F64(_) => dispatch!(F64, f64),
            _ => Err(Error::UnsupportedDTypeForOp {
                op: "powf",
                dtype: self.dtype(),
            }),
        }
    }

    fn pow(
        &self,
        lhs_layout: LayoutRef<'_>,
        rhs: &Self,
        rhs_layout: LayoutRef<'_>,
    ) -> Result<Self> {
        if self.dtype() != rhs.dtype() {
            return Err(Error::DTypeMismatch {
                lhs: self.dtype(),
                rhs: rhs.dtype(),
            });
        }
        macro_rules! dispatch {
            ($variant:ident, $ty:ty) => {
                match (self, rhs) {
                    (Self::$variant(lhs), Self::$variant(rhs)) => Ok(Self::$variant(aligned(
                        pow_map(lhs, lhs_layout, rhs, rhs_layout)?,
                    )?)),
                    _ => unreachable!(),
                }
            };
        }

        match self {
            Self::BF16(_) => dispatch!(BF16, bf16),
            Self::F16(_) => dispatch!(F16, f16),
            Self::F32(_) => dispatch!(F32, f32),
            Self::F64(_) => dispatch!(F64, f64),
            _ => Err(Error::UnsupportedDTypeForOp {
                op: "pow",
                dtype: self.dtype(),
            }),
        }
    }
}
fn affine_map<T: Copy>(
    values: &[T],
    layout: LayoutRef<'_>,
    map: impl Fn(T) -> T,
) -> Result<AlignedBuffer<T>> {
    let values = ValidatedValues::new(values, layout)?;
    aligned_try_iter(
        layout
            .strided_index()
            .map(|index| Ok(map(values.read(index)))),
    )
}

fn elu_map<T: FloatElement>(
    values: &[T],
    layout: LayoutRef<'_>,
    alpha: f64,
) -> Result<AlignedBuffer<T>> {
    let values = ValidatedValues::new(values, layout)?;
    aligned_try_iter(layout.strided_index().map(|index| {
        let value = values.read(index).to_f64();
        let output = if value > 0.0 {
            value
        } else {
            alpha * value.exp_m1()
        };
        Ok(T::from_f64(output))
    }))
}

fn powf_map<T: FloatElement>(
    values: &[T],
    layout: LayoutRef<'_>,
    exponent: f64,
) -> Result<AlignedBuffer<T>> {
    let values = ValidatedValues::new(values, layout)?;
    aligned_try_iter(
        layout
            .strided_index()
            .map(|index| Ok(T::from_f64(values.read(index).to_f64().powf(exponent)))),
    )
}

fn pow_map<T: FloatElement>(
    lhs: &[T],
    lhs_layout: LayoutRef<'_>,
    rhs: &[T],
    rhs_layout: LayoutRef<'_>,
) -> Result<AlignedBuffer<T>> {
    if lhs_layout.shape() != rhs_layout.shape() {
        return Err(Error::ShapeMismatchBinary {
            lhs: lhs_layout.dims().to_vec(),
            rhs: rhs_layout.dims().to_vec(),
        });
    }
    let lhs = ValidatedValues::new(lhs, lhs_layout)?;
    let rhs = ValidatedValues::new(rhs, rhs_layout)?;
    aligned_try_iter(
        lhs_layout
            .strided_index()
            .zip(rhs_layout.strided_index())
            .map(|(lhs_index, rhs_index)| {
                let base = lhs.read(lhs_index).to_f64();
                let exponent = rhs.read(rhs_index).to_f64();
                Ok(T::from_f64(base.powf(exponent)))
            }),
    )
}
