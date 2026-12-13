//! Stable log-domain reductions. Work in F64 like the eager normalization
//! kernels and only round the final output to the input storage precision.
use super::{Expr, invalid};
use crate::{DType, Error, Result};

impl Expr {
    fn logits(&self) -> Result<Self> {
        if !self.spec.dtype.is_float() {
            return Err(invalid("expected floating-point logits"));
        }
        self.to_dtype(DType::F64)
    }

    /// Equal infinite maxima have centered value zero. Do not replace finite
    /// ties with constants: their derivatives must still pass through `x`.
    fn center_logits(&self, max: &Self) -> Result<Self> {
        let delta = self.sub(max)?;
        let infinite_tie = delta.ne(&delta)?.mul(&self.eq(max)?)?;
        infinite_tie.where_cond(&self.scalar(0.)?, &delta)
    }

    pub fn softmax(&self, dim: usize) -> Result<Self> {
        self.probabilities(dim, None, false)
    }
    pub fn log_softmax(&self, dim: usize) -> Result<Self> {
        self.probabilities(dim, None, true)
    }
    pub fn masked_softmax(&self, mask: &Self, dim: usize) -> Result<Self> {
        self.probabilities(dim, Some(mask), false)
    }
    fn probabilities(&self, dim: usize, mask: Option<&Self>, log: bool) -> Result<Self> {
        let shape = &self.spec.shape;
        let width = *shape.dims().get(dim).ok_or(Error::InvalidDim {
            dim,
            rank: shape.rank(),
        })?;
        let x = self.logits()?;
        let mask = mask
            .map(|m| {
                if m.spec.dtype != DType::U8 {
                    return Err(Error::UnexpectedDType {
                        expected: DType::U8,
                        actual: m.spec.dtype,
                    });
                }
                m.broadcast_as(shape)?.to_dtype(DType::F64)
            })
            .transpose()?;
        if width == 0 {
            return x.to_dtype(self.spec.dtype);
        }
        let zero = x.scalar(0.)?;
        let x = match &mask {
            Some(m) => m.where_cond(&x, &x.scalar(f64::NEG_INFINITY)?)?,
            None => x,
        };
        let max = x.max(&[dim], true)?.stop_gradient()?;
        let centered = x.center_logits(&max)?;
        let weights = centered.exp()?;
        let weights = match &mask {
            Some(m) => m.where_cond(&weights, &zero)?,
            None => weights,
        };
        let total = weights.sum(&[dim], true)?;
        let result = if let Some(m) = mask {
            // Avoid 0/0 both in the primal and in the linearized graph.
            let safe = total.eq(&zero)?.where_cond(&x.scalar(1.)?, &total)?;
            m.where_cond(&weights.div(&safe)?, &zero)?
        } else if log {
            centered.sub(&total.log()?)?
        } else {
            weights.div(&total)?
        };
        result.to_dtype(self.spec.dtype)
    }

    pub fn log_sum_exp(&self, dims: &[usize]) -> Result<Self> {
        self.log_sum_exp_dims(dims, false)
    }
    pub fn log_sum_exp_keepdim(&self, dims: &[usize]) -> Result<Self> {
        self.log_sum_exp_dims(dims, true)
    }
    pub fn log_sum_exp_dims(&self, dims: &[usize], keepdim: bool) -> Result<Self> {
        if dims.is_empty() {
            return Ok(self.clone());
        }
        let mut axes = dims.to_vec();
        axes.sort_unstable();
        axes.dedup();
        let x = self.logits()?;
        let max = x.max(&axes, true)?;
        let value = x
            .center_logits(&max)?
            .exp()?
            .sum(&axes, true)?
            .log()?
            .add(&max)?
            .to_dtype(self.spec.dtype)?;
        if keepdim {
            return Ok(value);
        }
        let shape = self
            .spec
            .shape
            .dims()
            .iter()
            .enumerate()
            .filter_map(|(i, &n)| (!axes.contains(&i)).then_some(n))
            .collect::<Vec<_>>();
        value.reshape(shape)
    }
}
