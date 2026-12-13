//! Scale by the largest magnitude before taking powers, to avoid overflow
//! even for a finite vector whose unscaled sum of squares is infinite.
use super::{Expr, invalid};
use crate::{DType, Error, Result};

impl Expr {
    fn vector_input(&self, dim: usize) -> Result<Self> {
        if dim >= self.spec.shape.rank() {
            return Err(Error::InvalidDim {
                dim,
                rank: self.spec.shape.rank(),
            });
        }
        if !self.spec.dtype.is_float() {
            return Err(invalid("expected a floating-point vector"));
        }
        self.to_dtype(DType::F64)
    }
    // Return the original scale, scaled values, and norm of the scaled values.
    fn scaled_vector(&self, dim: usize, p: f64) -> Result<(Self, Self, Self)> {
        let scale = self.abs()?.max(&[dim], true)?;
        let zero = scale.eq(&self.scalar(0.)?)?;
        let one = self.scalar(1.)?;
        let safe = zero.where_cond(&one, &scale)?;
        let unit = self.div(&safe)?;
        if p.is_infinite() {
            return Ok((scale, unit, one));
        }
        let trivial = zero.add(&scale.eq(&self.scalar(f64::INFINITY)?)?)?;
        let mass = unit.abs()?.powf(p)?.sum(&[dim], true)?;
        let factor = trivial.where_cond(&one, &mass)?.powf(1. / p)?;
        Ok((scale, unit, factor))
    }
    pub fn vector_norm(&self, dim: usize, p: f64, keepdim: bool) -> Result<Self> {
        if p.is_nan() || p < 0. {
            return Err(invalid("p must be nonnegative"));
        }
        let x = self.vector_input(dim)?;
        let n = if x.spec.shape.elem_count() == 0 {
            x.sum(&[dim], keepdim)?
        } else if p == 0. {
            x.ne(&x.scalar(0.)?)?.sum(&[dim], keepdim)?
        } else {
            let (scale, _, factor) = x.scaled_vector(dim, p)?;
            let n = scale.mul(&factor)?;
            if keepdim {
                n
            } else {
                let mut dims = x.spec.shape.dims().to_vec();
                dims.remove(dim);
                n.reshape(dims)?
            }
        };
        n.to_dtype(self.spec.dtype)
    }
    pub fn normalize(&self, dim: usize, p: f64, eps: f64) -> Result<Self> {
        if p.is_nan() || p <= 0. {
            return Err(invalid("p must be positive"));
        }
        if !eps.is_finite() || eps < 0. {
            return Err(invalid("eps must be finite and nonnegative"));
        }
        let x = self.vector_input(dim)?;
        if x.spec.shape.elem_count() == 0 {
            return Ok(self.clone());
        }
        let (scale, unit, factor) = x.scaled_vector(dim, p)?;
        let normalized = unit.div(&factor)?;
        let result = if eps > 0. {
            let epsilon = x.scalar(eps)?;
            scale
                .mul(&factor)?
                .lt(&epsilon)?
                .where_cond(&x.div(&epsilon)?, &normalized)?
        } else {
            let zero = x.scalar(0.)?;
            scale.eq(&zero)?.where_cond(&zero, &normalized)?
        };
        result.to_dtype(self.spec.dtype)
    }
    pub fn cosine_similarity(&self, other: &Self, dim: usize, eps: f64) -> Result<Self> {
        if self.spec.dtype != other.spec.dtype {
            return Err(Error::DTypeMismatch {
                lhs: self.spec.dtype,
                rhs: other.spec.dtype,
            });
        }
        if !self.spec.dtype.is_float() {
            return Err(invalid("expected floating-point vectors"));
        }
        let shape = self
            .spec
            .shape
            .broadcast_shape_binary_op(&other.spec.shape)?;
        let norm = |x: &Self| {
            x.broadcast_as(&shape)?
                .to_dtype(DType::F64)?
                .normalize(dim, 2., eps)
        };
        norm(self)?
            .mul(&norm(other)?)?
            .sum(&[dim], false)?
            .to_dtype(self.spec.dtype)
    }
}
