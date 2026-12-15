//! Elementwise, reduction and fixed-index decompositions over the tensor IR.
use super::{Expr, array::ids, invalid};
use crate::{DType, Result, Tensor, TensorIndex};

impl Expr {
    pub fn affine(&self, mul: f64, add: f64) -> Result<Self> {
        self.mul(&self.scalar(mul)?)?.add(&self.scalar(add)?)
    }
    pub fn elu(&self, alpha: f64) -> Result<Self> {
        let zero = self.scalar(0.)?;
        let positive = self.gt(&zero)?;
        let negative = positive.where_cond(&zero, self)?;
        positive.where_cond(self, &negative.expm1()?.mul(&self.scalar(alpha)?)?)
    }
    pub fn powi_scalar(&self, mut exponent: u32) -> Result<Self> {
        if exponent == 0 {
            return self.scalar(1.)?.broadcast_as(&self.spec.shape);
        }
        let mut x = self.clone();
        let mut product = None::<Self>;
        while exponent > 0 {
            if exponent & 1 != 0 {
                product = Some(match product {
                    Some(y) => y.mul(&x)?,
                    None => x.clone(),
                })
            }
            exponent >>= 1;
            if exponent != 0 {
                x = x.square()?
            }
        }
        Ok(product.expect("positive power"))
    }
    /// Explicitly select ties so the input receives their full derivative.
    pub fn clamp_tensor(&self, min: Option<&Self>, max: Option<&Self>) -> Result<Self> {
        if min.is_none() && max.is_none() {
            return Err(invalid("clamp requires a bound"));
        }
        let mut out = self.clone();
        for (bound, lower) in [(min, true), (max, false)] {
            if let Some(b) = bound {
                let keep = if lower { out.ge(b)? } else { out.le(b)? };
                let keep = b.ne(b)?.where_cond(&self.scalar(1.)?, &keep)?;
                out = keep.where_cond(&out, b)?;
            }
        }
        Ok(out)
    }
    pub fn clamp(&self, min: f64, max: f64) -> Result<Self> {
        self.clamp_tensor(Some(&self.scalar(min)?), Some(&self.scalar(max)?))
    }
    pub fn clamp_min(&self, min: f64) -> Result<Self> {
        self.clamp_tensor(Some(&self.scalar(min)?), None)
    }
    pub fn clamp_max(&self, max: f64) -> Result<Self> {
        self.clamp_tensor(None, Some(&self.scalar(max)?))
    }
    pub fn nan_to_num(&self, nan: f64, posinf: Option<f64>, neginf: Option<f64>) -> Result<Self> {
        let limit = match self.spec.dtype {
            DType::F32 => f32::MAX as f64,
            DType::F64 => f64::MAX,
            DType::F16 => half::f16::MAX.to_f64(),
            DType::BF16 => half::bf16::MAX.to_f64(),
            _ => return Ok(self.clone()),
        };
        let x = self
            .eq(&self.scalar(f64::INFINITY)?)?
            .where_cond(&self.scalar(posinf.unwrap_or(limit))?, self)?;
        let x = self
            .eq(&self.scalar(f64::NEG_INFINITY)?)?
            .where_cond(&self.scalar(neginf.unwrap_or(-limit))?, &x)?;
        self.ne(self)?.where_cond(&self.scalar(nan)?, &x)
    }
    pub fn tril(&self, diagonal: isize) -> Result<Self> {
        self.triangle(diagonal, false)
    }
    pub fn triu(&self, diagonal: isize) -> Result<Self> {
        self.triangle(diagonal, true)
    }
    fn triangle(&self, diagonal: isize, upper: bool) -> Result<Self> {
        let rank = self.dims().len();
        if rank < 2 {
            return Err(invalid("matrix required"));
        }
        let shape = &self.dims()[rank - 2..];
        let mask = if upper {
            Tensor::triu_mask(shape, diagonal, &self.spec.device)?
        } else {
            Tensor::tril_mask(shape, diagonal, &self.spec.device)?
        };
        self.constant(&mask)?.where_cond(&self.scalar(0.)?, self)
    }
    pub fn norm_l1(&self) -> Result<Self> {
        self.abs()?.sum_all()
    }
    pub fn norm(&self) -> Result<Self> {
        self.flatten_all()?.vector_norm(0, 2., false)
    }
    pub fn mask_fill(&self, mask: &Self, value: f64) -> Result<Self> {
        mask.where_cond(&self.scalar(value)?, self)
    }
    pub fn masked_sum(&self, mask: &Self, dims: &[usize], keep: bool) -> Result<Self> {
        mask.where_cond(self, &self.scalar(0.)?)?.sum(dims, keep)
    }
    pub fn masked_mean(&self, mask: &Self, dims: &[usize], keep: bool) -> Result<Self> {
        let sum = self.masked_sum(mask, dims, keep)?;
        let shape = self
            .spec
            .shape
            .broadcast_shape_binary_op(&mask.spec.shape)?;
        let ones = mask
            .where_cond(&self.scalar(1.)?, &self.scalar(0.)?)?
            .broadcast_as(shape)?;
        sum.div(&ones.sum(dims, keep)?.maximum(&self.scalar(1.)?)?)
    }
    pub fn nan_sum(&self, dim: usize, keep: bool) -> Result<Self> {
        self.masked_sum(&self.eq(self)?, &[dim], keep)
    }
    pub fn nan_mean(&self, dim: usize, keep: bool) -> Result<Self> {
        let mask = self.eq(self)?;
        self.masked_sum(&mask, &[dim], keep)?
            .div(&mask.sum(&[dim], keep)?)
    }
    pub fn nan_min(&self, dim: usize, keep: bool) -> Result<Self> {
        self.nan_extreme(dim, keep, false)
    }
    pub fn nan_max(&self, dim: usize, keep: bool) -> Result<Self> {
        self.nan_extreme(dim, keep, true)
    }
    fn nan_extreme(&self, dim: usize, keep: bool, max: bool) -> Result<Self> {
        let valid = self.eq(self)?;
        let limit = if max {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
        let x = valid.where_cond(self, &self.scalar(limit)?)?;
        let out = if max {
            x.max(&[dim], keep)?
        } else {
            x.min(&[dim], keep)?
        };
        valid
            .sum(&[dim], keep)?
            .where_cond(&out, &self.scalar(f64::NAN)?)
    }
    /// Pairwise tree with no division. A zero factor keeps the derivative
    /// from the other factors, including when several factors vanish.
    pub fn prod(&self, dims: &[usize], keep: bool) -> Result<Self> {
        let mut axes = dims.to_vec();
        axes.sort_unstable();
        if axes.windows(2).any(|w| w[0] == w[1]) {
            return Err(invalid("duplicate product axis"));
        }
        let mut x = self.clone();
        for &dim in axes.iter().rev() {
            let mut n = x.dim(dim)?;
            if n == 0 {
                let mut shape = x.dims().to_vec();
                shape[dim] = 1;
                x = self.scalar(1.)?.broadcast_as(shape)?
            }
            while n > 1 {
                let half = n.div_ceil(2);
                let a = x.narrow(dim, 0, half)?;
                let mut b = x.narrow(dim, half, n - half)?;
                if n % 2 == 1 {
                    let mut shape = b.dims().to_vec();
                    shape[dim] = 1;
                    b = Self::cat(&[&b, &self.scalar(1.)?.broadcast_as(shape)?], dim)?
                }
                x = a.mul(&b)?;
                n = half;
            }
            if !keep {
                x = x.squeeze(dim)?
            }
        }
        Ok(x)
    }
    pub fn cumsum(&self, dim: usize) -> Result<Self> {
        self.prefix(dim, false)
    }
    pub fn cumprod(&self, dim: usize) -> Result<Self> {
        self.prefix(dim, true)
    }
    fn prefix(&self, dim: usize, mul: bool) -> Result<Self> {
        let n = self.dim(dim)?;
        let mut out = self.clone();
        let mut width = 1;
        while width < n {
            let left = out.narrow(dim, 0, n - width)?;
            let right = out.narrow(dim, width, n - width)?;
            let tail = if mul {
                left.mul(&right)?
            } else {
                left.add(&right)?
            };
            out = Self::cat(&[&out.narrow(dim, 0, width)?, &tail], dim)?;
            width = width.saturating_mul(2);
        }
        Ok(out)
    }

    pub fn take(&self, indexes: &Tensor, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        let mut shape = self.dims().to_vec();
        shape.splice(dim..=dim, indexes.dims().iter().copied());
        self.index_select(&indexes.flatten_all()?, dim)?
            .reshape(shape)
    }
    pub fn embedding(&self, indexes: &Tensor) -> Result<Self> {
        if self.dims().len() != 2 || indexes.rank() != 1 {
            return Err(invalid("embedding requires a matrix"));
        }
        self.take(indexes, 0)
    }
    fn coordinates(&self) -> Result<Tensor> {
        ids(self.spec.shape.elem_count())?.reshape(&self.spec.shape)
    }
    pub fn gather_nd(&self, indexes: &Tensor) -> Result<Self> {
        self.read_flat(&self.coordinates()?.gather_nd(indexes)?)
    }
    pub fn mask_select(&self, mask: &Tensor) -> Result<Self> {
        self.read_flat(&self.coordinates()?.mask_select(mask)?)
    }
    pub fn slice_scatter(&self, source: &Self, dim: usize, start: usize) -> Result<Self> {
        let n = self.dim(dim)?;
        let size = source.dim(dim)?;
        let end = start
            .checked_add(size)
            .filter(|&e| e <= n)
            .ok_or_else(|| invalid("slice scatter outside target"))?;
        Self::cat(
            &[
                &self.narrow(dim, 0, start)?,
                source,
                &self.narrow(dim, end, n - end)?,
            ],
            dim,
        )
    }
    pub fn slice_scatter0(&self, source: &Self, start: usize) -> Result<Self> {
        self.slice_scatter(source, 0, start)
    }
    // Use a coordinate-only plan to preserve last-write-wins semantics.
    fn overwrite(
        &self,
        source: &Self,
        plan: impl FnOnce(&Tensor, &Tensor) -> Result<Tensor>,
    ) -> Result<Self> {
        let n = self.spec.shape.elem_count();
        let a = self.coordinates()?;
        let b = source.coordinates()?.add_scalar(n as i64)?;
        let map = plan(&a, &b)?;
        Self::cat(&[&self.flatten_all()?, &source.flatten_all()?], 0)?.read_flat(&map)
    }
    pub fn slice_assign(&self, key: &[TensorIndex], source: &Self) -> Result<Self> {
        self.overwrite(source, |a, b| a.slice_assign(key, b))
    }
    pub fn slice_fill(&self, key: &[TensorIndex], value: f64) -> Result<Self> {
        self.slice_assign(key, &self.scalar(value)?)
    }
    pub fn select_assign(&self, indexes: &Tensor, source: &Self, dim: usize) -> Result<Self> {
        self.overwrite(source, |a, b| a.select_assign(indexes, b, dim))
    }
    pub fn scatter(&self, indexes: &Tensor, source: &Self, dim: usize) -> Result<Self> {
        self.overwrite(source, |a, b| a.scatter(indexes, b, dim))
    }
    pub fn scatter_nd(&self, indexes: &Tensor, source: &Self, add: bool) -> Result<Self> {
        if !add {
            return self.overwrite(source, |a, b| a.scatter_nd(indexes, b, false));
        }
        let coords = self.coordinates()?.gather_nd(indexes)?;
        let src = source.broadcast_as(coords.shape())?.flatten_all()?;
        self.flatten_all()?
            .index_add(&coords.flatten_all()?, &src, 0)?
            .reshape(&self.spec.shape)
    }
}

impl Expr {
    pub fn advanced_index(&self, key: &[crate::AdvancedIndex<'_>]) -> Result<Self> {
        if key
            .iter()
            .all(|i| matches!(i, crate::AdvancedIndex::Basic(_)))
        {
            let basic = key
                .iter()
                .map(|i| match i {
                    crate::AdvancedIndex::Basic(i) => *i,
                    _ => unreachable!(),
                })
                .collect::<Vec<_>>();
            return self.slice(&basic);
        }
        self.read_flat(&self.coordinates()?.advanced_index(key)?)
    }
    /// Integer exponents are fixed data, like the coordinates of a gather.
    /// Mask inactive bases before exponentiation to avoid undefined partials.
    pub fn powi(&self, exponents: &Tensor) -> Result<Self> {
        if !exponents.dtype().is_int() {
            return Err(invalid("powi requires integer exponents"));
        }
        let shape = self
            .spec
            .shape
            .broadcast_shape_binary_op(exponents.shape())?;
        let exponents = exponents.to_dtype(DType::I64)?;
        let unique = exponents
            .flatten_all()?
            .to_vec::<i64>()?
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>();
        let one = self.scalar(1.)?;
        let mut out = one.broadcast_as(&shape)?;
        for k in unique {
            let k = i32::try_from(k).map_err(|_| invalid("integer power exceeds i32"))?;
            if k == 0 {
                continue;
            }
            let mask = self.constant(&exponents.eq_scalar(i64::from(k))?)?;
            let x = mask.where_cond(self, &one)?.powi_scalar(k.unsigned_abs())?;
            let value = if k < 0 { one.div(&x)? } else { x };
            out = mask.where_cond(&value, &out)?;
        }
        Ok(out)
    }
}
