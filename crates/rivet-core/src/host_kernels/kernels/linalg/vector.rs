//! Dot products and Euclidean norms.
use super::blas::BlasOps;
use crate::host_kernels::AlignedBuffer;
use crate::host_kernels::kernels::float::FloatElement;
use crate::host_kernels::storage::aligned_one;
use crate::host_kernels::storage::{HostStorage, aligned};
use crate::tensor::ValidatedValues;
use crate::{Error, LayoutRef, Result};

pub(super) trait VectorOps: Sized {
    fn dot(&self, lhs_layout: LayoutRef<'_>, rhs: &Self, rhs_layout: LayoutRef<'_>)
    -> Result<Self>;
    fn norm(&self, layout: LayoutRef<'_>) -> Result<Self>;
}

impl VectorOps for HostStorage {
    fn dot(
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
        if lhs_layout.dims().len() != 1
            || rhs_layout.dims().len() != 1
            || lhs_layout.shape() != rhs_layout.shape()
        {
            return Err(Error::ShapeMismatchBinary {
                lhs: lhs_layout.dims().to_vec(),
                rhs: rhs_layout.dims().to_vec(),
            });
        }
        if let Some(output) = self.blas_dot(lhs_layout, rhs, rhs_layout)? {
            return Ok(output);
        }
        macro_rules! dispatch {
            ($variant:ident, $ty:ty) => {
                match (self, rhs) {
                    (Self::$variant(lhs), Self::$variant(rhs)) => Ok(Self::$variant(aligned(
                        dot_map(lhs, lhs_layout, rhs, rhs_layout)?,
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
                op: "dot",
                dtype: self.dtype(),
            }),
        }
    }

    fn norm(&self, layout: LayoutRef<'_>) -> Result<Self> {
        if let Some(output) = self.blas_norm(layout)? {
            return Ok(output);
        }
        macro_rules! dispatch {
            ($variant:ident, $ty:ty) => {
                if let Self::$variant(values) = self {
                    Ok(Self::$variant(aligned(norm_map(values, layout)?)?))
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
                op: "norm",
                dtype: self.dtype(),
            }),
        }
    }
}
fn dot_map<T: FloatElement>(
    lhs: &[T],
    lhs_layout: LayoutRef<'_>,
    rhs: &[T],
    rhs_layout: LayoutRef<'_>,
) -> Result<AlignedBuffer<T>> {
    if lhs_layout.dims().len() != 1
        || rhs_layout.dims().len() != 1
        || lhs_layout.shape() != rhs_layout.shape()
    {
        return Err(Error::ShapeMismatchBinary {
            lhs: lhs_layout.dims().to_vec(),
            rhs: rhs_layout.dims().to_vec(),
        });
    }
    let lhs = ValidatedValues::new(lhs, lhs_layout)?;
    let rhs = ValidatedValues::new(rhs, rhs_layout)?;
    let mut sum = 0.0;
    for (lhs_index, rhs_index) in lhs_layout.strided_index().zip(rhs_layout.strided_index()) {
        sum += lhs.read(lhs_index).to_f64() * rhs.read(rhs_index).to_f64();
    }
    aligned_one(T::from_f64(sum))
}

fn norm_map<T: FloatElement>(values: &[T], layout: LayoutRef<'_>) -> Result<AlignedBuffer<T>> {
    let values = ValidatedValues::new(values, layout)?;
    // Squared F16/BF16/F32 values fit in the F64 accumulator. Only F64
    // needs a running scale to avoid overflow or underflow before sqrt.
    if size_of::<T>() < size_of::<f64>() {
        let mut sum = 0.0;
        for index in layout.strided_index() {
            let value = values.read(index).to_f64();
            sum += value * value;
        }
        return aligned_one(T::from_f64(sum.sqrt()));
    }
    let mut scale = 0.0;
    let mut sum = 1.0;
    for index in layout.strided_index() {
        let x = values.read(index).to_f64().abs();
        if x.is_nan() {
            return aligned_one(T::from_f64(x));
        }
        if x > scale {
            let ratio = scale / x;
            sum = 1.0 + sum * ratio * ratio;
            scale = x;
        } else if x != 0.0 && x.is_finite() {
            let ratio = x / scale;
            sum += ratio * ratio;
        }
    }
    aligned_one(T::from_f64(scale * sum.sqrt()))
}
