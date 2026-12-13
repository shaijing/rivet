//! Static reductions expressed in existing differentiable primitives. As in
//! the eager CUDA path, shift by the first sample before taking the mean.
use super::{Expr, invalid};
use crate::{DType, Device, Error, Result, Tensor};

impl Expr {
    fn centered(&self, axes: &[usize]) -> Result<(Self, Self, Self)> {
        let first = Tensor::from_slice(&[0i64], 1, &Device::Cpu)?;
        let mut origin = self.clone();
        for &axis in axes {
            origin = origin.index_select(&first, axis)?;
        }
        let shifted = self.sub(&origin)?;
        let average = shifted.mean(axes, true)?;
        Ok((shifted.sub(&average)?, average, origin))
    }
    fn statistic(
        &self,
        axes: &[usize],
        keep: bool,
        correction: usize,
        stddev: bool,
        include_mean: bool,
    ) -> Result<(Self, Option<Self>)> {
        let op = if stddev { "std" } else { "var" };
        let dtype = self.spec.dtype;
        if !dtype.is_float() {
            return Err(Error::UnsupportedDTypeForOp { op, dtype });
        }
        let dims = self.spec.shape.dims();
        let mut axes = axes.to_vec();
        axes.sort_unstable();
        if axes.windows(2).any(|a| a[0] == a[1]) {
            return Err(invalid("duplicate reduction axis"));
        }
        let mut width = 1usize;
        for &dim in &axes {
            let &n = dims.get(dim).ok_or(Error::InvalidDim {
                dim,
                rank: dims.len(),
            })?;
            if n == 0 {
                return Err(Error::EmptyReduction { op, dim });
            }
            width = width
                .checked_mul(n)
                .ok_or(Error::ShapeElementCountOverflow)?;
        }
        if width <= correction {
            return Err(Error::InvalidReduction {
                op,
                dim: axes.first().copied().unwrap_or(0),
                minimum: correction.saturating_add(1),
                actual: width,
            });
        }
        let (values, average, origin) = self.to_dtype(DType::F64)?.centered(&axes)?;
        let ss = values.square()?.sum(&axes, keep)?;
        let variance = ss.div(&ss.scalar((width - correction) as f64)?)?;
        let value = if stddev {
            // Numeric predicates have zero tangent. Avoid evaluating sqrt' at
            // zero, and suppress the whole derivative on constant groups.
            let positive = variance.scalar(0.)?.lt(&variance)?;
            let zero = variance.scalar(1.)?.sub(&positive)?;
            variance.add(&zero)?.sqrt()?.mul(&positive)?
        } else {
            variance
        };
        let mean = if include_mean {
            Some(
                average
                    .add(&origin)?
                    .reshape(value.spec.shape.clone())?
                    .to_dtype(dtype)?,
            )
        } else {
            None
        };
        Ok((value.to_dtype(dtype)?, mean))
    }
    pub fn var(&self, axes: &[usize], keep: bool, correction: usize) -> Result<Self> {
        Ok(self.statistic(axes, keep, correction, false, false)?.0)
    }
    pub fn std(&self, axes: &[usize], keep: bool, correction: usize) -> Result<Self> {
        Ok(self.statistic(axes, keep, correction, true, false)?.0)
    }
    pub fn var_mean(&self, axes: &[usize], keep: bool, correction: usize) -> Result<(Self, Self)> {
        let (value, mean) = self.statistic(axes, keep, correction, false, true)?;
        Ok((value, mean.expect("requested mean")))
    }
    pub fn std_mean(&self, axes: &[usize], keep: bool, correction: usize) -> Result<(Self, Self)> {
        let (value, mean) = self.statistic(axes, keep, correction, true, true)?;
        Ok((value, mean.expect("requested mean")))
    }
    pub fn layer_norm(
        &self,
        shape: &[usize],
        weight: Option<&Self>,
        bias: Option<&Self>,
        eps: f64,
    ) -> Result<Self> {
        self.normalize_features(shape, weight, bias, eps, true)
    }
    pub fn rms_norm(&self, shape: &[usize], weight: Option<&Self>, eps: f64) -> Result<Self> {
        self.normalize_features(shape, weight, None, eps, false)
    }
    fn normalize_features(
        &self,
        shape: &[usize],
        weight: Option<&Self>,
        bias: Option<&Self>,
        eps: f64,
        center: bool,
    ) -> Result<Self> {
        let dtype = self.spec.dtype;
        let dims = self.spec.shape.dims();
        if !dtype.is_float() {
            return Err(invalid("expected floating-point features"));
        }
        if shape.is_empty() || shape.contains(&0) || !dims.ends_with(shape) {
            return Err(invalid(
                "normalized_shape must match a nonempty trailing feature shape",
            ));
        }
        if !eps.is_finite() || eps <= 0. {
            return Err(invalid("eps must be finite and positive"));
        }
        let parameter = |p: &Self| {
            self.check_scan_peer(p)?;
            if p.spec.dtype != dtype {
                return Err(Error::DTypeMismatch {
                    lhs: dtype,
                    rhs: p.spec.dtype,
                });
            }
            p.broadcast_as(shape)?.to_dtype(DType::F64)
        };
        let weight = weight.map(parameter).transpose()?;
        let bias = bias.map(parameter).transpose()?;
        let axes = (dims.len() - shape.len()..dims.len()).collect::<Vec<_>>();
        let x = self.to_dtype(DType::F64)?;
        let values = if center { x.centered(&axes)?.0 } else { x };
        let inv = values
            .square()?
            .mean(&axes, true)?
            .add(&values.scalar(eps)?)?
            .rsqrt()?;
        let mut result = values.mul(&inv)?;
        if let Some(w) = weight {
            result = result.mul(&w)?;
        }
        if let Some(b) = bias {
            result = result.add(&b)?;
        }
        result.to_dtype(dtype)
    }
}
