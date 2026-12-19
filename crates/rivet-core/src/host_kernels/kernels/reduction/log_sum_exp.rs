//! Log-sum-exp over a single axis.
use super::axis::{input_base_index, output_coordinates, output_dims_for_dim};
use crate::Shape;
use crate::host_kernels::kernels::float::FloatElement;
use crate::host_kernels::storage::{HostStorage, aligned};
use crate::host_kernels::{AlignedBuffer, AlignedBufferBuilder};
use crate::tensor::ValidatedValues;
use crate::{Error, LayoutRef, Result};

pub(super) trait LogSumExpOps: Sized {
    fn log_sum_exp(&self, layout: LayoutRef<'_>, dim: usize) -> Result<Self>;
}

impl LogSumExpOps for HostStorage {
    fn log_sum_exp(&self, layout: LayoutRef<'_>, dim: usize) -> Result<Self> {
        macro_rules! dispatch {
            ($variant:ident, $ty:ty) => {
                if let Self::$variant(values) = self {
                    Ok(Self::$variant(aligned(log_sum_exp_map(
                        values, layout, dim,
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
                op: "log_sum_exp",
                dtype: self.dtype(),
            }),
        }
    }
}
fn log_sum_exp_map<T: FloatElement>(
    values: &[T],
    layout: LayoutRef<'_>,
    dim: usize,
) -> Result<AlignedBuffer<T>> {
    if dim >= layout.dims().len() {
        return Err(Error::InvalidDim {
            dim,
            rank: layout.dims().len(),
        });
    }
    let reduce_len = layout.dims()[dim];
    if reduce_len == 0 {
        return Err(Error::EmptyReduction {
            op: "log_sum_exp",
            dim,
        });
    }

    let values = ValidatedValues::new(values, layout)?;
    let output_dims = output_dims_for_dim(layout.dims(), dim, false);
    let output_len = Shape::from(output_dims.clone()).checked_elem_count()?;
    let mut builder = AlignedBufferBuilder::new(output_len)?;
    for output_index in 0..output_len {
        let coordinates = output_coordinates(&output_dims, output_index);
        let base = input_base_index(layout, dim, &coordinates, false)?;
        let mut maximum = f64::NEG_INFINITY;
        let mut has_nan = false;
        for offset in 0..reduce_len {
            let index = base
                .checked_add(
                    offset
                        .checked_mul(layout.stride()[dim])
                        .ok_or(Error::StorageOutOfBounds)?,
                )
                .ok_or(Error::StorageOutOfBounds)?;
            let value = values.read(index).to_f64();
            has_nan |= value.is_nan();
            maximum = maximum.max(value);
        }

        let result = if has_nan {
            f64::NAN
        } else if maximum.is_infinite() {
            maximum
        } else {
            let mut sum = 0.0;
            for offset in 0..reduce_len {
                let index = base
                    .checked_add(
                        offset
                            .checked_mul(layout.stride()[dim])
                            .ok_or(Error::StorageOutOfBounds)?,
                    )
                    .ok_or(Error::StorageOutOfBounds)?;
                sum += (values.read(index).to_f64() - maximum).exp();
            }
            maximum + sum.ln()
        };
        builder.write_next(T::from_f64(result))?;
    }
    builder.finish().map_err(Into::into)
}
