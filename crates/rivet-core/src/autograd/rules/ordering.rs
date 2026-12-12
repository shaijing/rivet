//! A quantile is piecewise linear in its two selected values. Keep only
//! their logical indices, so the original input can be released immediately.
use crate::autograd::{VjpRule, graph::SavedTensor};
use crate::cpu_backend::math::FloatElement;
use crate::{DType, Error, Result, Shape, Storage, StridedIndex, Tensor, WithDType};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub(crate) struct OrderingRule {
    ranks: Arc<Ranks>,
    transpose: bool,
}

#[derive(Debug)]
struct Ranks {
    indices: Arc<SavedTensor>,
    input: Shape,
    dtype: DType,
    dim: usize,
    fraction: f64,
}

impl OrderingRule {
    pub(in crate::autograd) fn push(&self, d: &Tensor) -> Result<Tensor> {
        Self {
            ranks: self.ranks.clone(),
            transpose: !self.transpose,
        }
        .apply(d)
    }

    pub(crate) fn quantile(input: &Tensor, indices: &Tensor, dim: usize, q: f64) -> Result<Self> {
        Ok(Self {
            ranks: Arc::new(Ranks {
                indices: indices.save_value("quantile")?,
                input: input.shape().clone(),
                dtype: input.dtype(),
                dim,
                fraction: (q * (input.dims()[dim] - 1) as f64).fract(),
            }),
            transpose: false,
        })
    }

    pub(crate) fn apply(&self, grad: &Tensor) -> Result<Tensor> {
        let Storage::Cpu(data) = self.ranks.indices.storage.as_ref();
        let (indices, rest) = i64::cpu_storage_as_slice(data)?.as_chunks::<2>();
        debug_assert!(rest.is_empty());
        let result = match (self.ranks.dtype, self.transpose) {
            (DType::F32, false) => self.ranks.scatter::<f32>(grad, indices),
            (DType::F64, false) => self.ranks.scatter::<f64>(grad, indices),
            (DType::F32, true) => self.ranks.interpolate::<f32>(grad, indices),
            (DType::F64, true) => self.ranks.interpolate::<f64>(grad, indices),
            (dtype, _) => Err(Error::UnsupportedDTypeForOp {
                op: "quantile_backward",
                dtype,
            }),
        }?;
        result.record([grad], || {
            Ok(VjpRule::Ordering(Self {
                ranks: self.ranks.clone(),
                transpose: !self.transpose,
            }))
        })
    }
}

impl Ranks {
    // The output and seed are F64 even for an F32 input. Round only
    // after weighting to avoid overflowing a representable contribution.
    fn scatter<T: FloatElement + WithDType>(
        &self,
        grad: &Tensor,
        indices: &[[i64; 2]],
    ) -> Result<Tensor> {
        let result = Tensor::zeros(&self.input, self.dtype, grad.device())?;
        if indices.is_empty() {
            return Ok(result);
        }
        let mut result = result
            .try_into_exclusive()
            .map_err(|_| Error::StorageAliasConflict {
                op: "quantile_backward",
            })?;
        let Storage::Cpu(storage) = &mut result.storage;
        let dst = T::cpu_storage_as_mut_slice(storage)?;
        let step = self.input.dims()[self.dim + 1..].iter().product::<usize>();
        let width = self.input.dims()[self.dim];
        grad.with_cpu_storage_inner(|storage, layout| {
            let seeds = f64::cpu_storage_ref_as_slice(storage)?;
            for (lane, (pair, offset)) in indices.iter().zip(layout.strided_index()).enumerate() {
                let base = (lane / step) * width * step + lane % step;
                let lo = base + pair[0] as usize * step;
                let hi = base + pair[1] as usize * step;
                let g = seeds[offset];
                if lo == hi {
                    dst[lo] = T::from_f64(g);
                } else {
                    dst[lo] = T::from_f64(g * (1. - self.fraction));
                    dst[hi] = T::from_f64(g * self.fraction);
                }
            }
            Ok(())
        })?;
        Ok(result.into_tensor())
    }

    fn interpolate<T: FloatElement + WithDType>(
        &self,
        grad: &Tensor,
        indices: &[[i64; 2]],
    ) -> Result<Tensor> {
        let mut shape = self.indices.layout.dims().to_vec();
        shape.pop(); // trailing pair of indices
        let mut dims = grad.dims().to_vec();
        let mut strides = grad.stride().to_vec();
        dims.remove(self.dim);
        let step = strides.remove(self.dim);
        let bases = StridedIndex::new(&dims, &strides, grad.layout().start_offset());
        grad.with_cpu_storage_inner(|storage, _| {
            let data = T::cpu_storage_ref_as_slice(storage)?;
            Tensor::from_exact_writer(shape, grad.device(), |out| {
                for (pair, base) in indices.iter().zip(bases) {
                    let lo = data[base + pair[0] as usize * step].to_f64();
                    let hi = data[base + pair[1] as usize * step].to_f64();
                    out.write_next(if lo == hi {
                        lo
                    } else {
                        lo * (1. - self.fraction) + hi * self.fraction
                    })?;
                }
                Ok(())
            })
        })
    }
}

impl OrderingRule {
    pub(in crate::autograd) fn inspection(&self) -> (&'static str, usize) {
        use crate::autograd::inspection::saved_bytes;

        ("quantile", saved_bytes([Some(&self.ranks.indices)]))
    }
}
