//! Stable sorting network on one array axis. Each stage is a fixed gather
//! followed by stopped comparisons and selects. Original positions break ties.
use super::{Expr, array::ids, invalid};
use crate::{DType, Device, Error, Result, Tensor};

impl Expr {
    fn positions(&self, dim: usize) -> Result<Self> {
        let n = self.dim(dim)?;
        let mut shape = vec![1; self.dims().len()];
        shape[dim] = n;
        self.constant(&ids(n)?.to_dtype(DType::F64)?.reshape(shape)?)?
            .broadcast_as(&self.spec.shape)
    }
    fn sort_pairs(
        &self,
        dim: usize,
        descending: bool,
        by_position: bool,
        positions: Option<Self>,
    ) -> Result<(Self, Self)> {
        if !self.spec.dtype.is_float() {
            return Err(invalid("sorting requires floating point values"));
        }
        let n = self.dim(dim)?;
        let len = n
            .checked_next_power_of_two()
            .ok_or(Error::ShapeElementCountOverflow)?;
        let mut x = self.to_dtype(DType::F64)?;
        if len > n {
            x = x.pad_axis_value(dim, len - n, f64::NAN)?
        }
        let mut ix = match positions {
            Some(i) => i.pad_axis_value(dim, len - n, f64::INFINITY)?,
            None => x.positions(dim)?,
        };
        let one = x.scalar(1.)?;
        let mut width = 2;
        while width <= len {
            let mut stride = width / 2;
            while stride > 0 {
                let partners = Tensor::from_vec(
                    (0..len).map(|i| (i ^ stride) as i64).collect(),
                    len,
                    &Device::Cpu,
                )?;
                let mut shape = vec![1; self.dims().len()];
                shape[dim] = len;
                let direction = Tensor::from_vec(
                    (0..len)
                        .map(|i| f64::from((i & stride == 0) == (i & width == 0)))
                        .collect(),
                    shape,
                    &Device::Cpu,
                )?;
                let other = x.index_select(&partners, dim)?;
                let oi = ix.index_select(&partners, dim)?;
                let before = if by_position {
                    ix.lt(&oi)?
                } else {
                    let gt = if descending {
                        x.gt(&other)?
                    } else {
                        x.lt(&other)?
                    };
                    let a = x.ne(&x)?;
                    let b = other.ne(&other)?;
                    let tie = ix.lt(&oi)?;
                    let finite = x.eq(&other)?.where_cond(&tie, &gt)?;
                    let nan_first = b.where_cond(&tie, &x.scalar(0.)?)?;
                    a.where_cond(&nan_first, &b.where_cond(&one, &finite)?)?
                };
                let keep = before.eq(&x.constant(&direction)?)?;
                x = keep.where_cond(&x, &other)?;
                ix = keep.where_cond(&ix, &oi)?;
                stride /= 2;
            }
            if width == len {
                break;
            }
            width *= 2;
        }
        Ok((
            x.narrow(dim, 0, n)?.to_dtype(self.spec.dtype)?,
            ix.narrow(dim, 0, n)?,
        ))
    }
    pub(super) fn pad_axis_value(&self, dim: usize, right: usize, value: f64) -> Result<Self> {
        let mut widths = vec![(0, 0); self.dims().len()];
        widths[dim] = (0, right);
        self.pad_constant(&widths, value)
    }
    pub fn sort_with_indices(&self, dim: usize, descending: bool) -> Result<(Self, Self)> {
        let (x, idx) = self.sort_pairs(dim, descending, false, None)?;
        Ok((x, idx.to_dtype(DType::I64)?))
    }
    pub fn sort(&self, dim: usize, descending: bool) -> Result<Self> {
        Ok(self.sort_with_indices(dim, descending)?.0)
    }
    pub fn topk_with_indices(
        &self,
        k: usize,
        dim: usize,
        largest: bool,
        sorted: bool,
    ) -> Result<(Self, Self)> {
        if k > self.dim(dim)? {
            return Err(invalid("topk exceeds axis length"));
        }
        let (x, i) = self.sort_pairs(dim, largest, false, None)?;
        let x = x.narrow(dim, 0, k)?;
        let i = i.narrow(dim, 0, k)?;
        let (x, i) = if sorted || k <= 1 {
            (x, i)
        } else {
            x.sort_pairs(dim, false, true, Some(i))?
        };
        Ok((x, i.to_dtype(DType::I64)?))
    }
    pub fn topk(&self, k: usize, dim: usize, largest: bool, sorted: bool) -> Result<Self> {
        Ok(self.topk_with_indices(k, dim, largest, sorted)?.0)
    }
    fn cumulative_extreme(&self, dim: usize, max: bool) -> Result<(Self, Self)> {
        let n = self.dim(dim)?;
        let mut x = self.clone();
        let mut i = self.positions(dim)?;
        let mut stride = 1;
        while stride < n {
            let shift = i32::try_from(stride).map_err(|_| Error::ShapeElementCountOverflow)?;
            let earlier = x.roll(shift, dim)?;
            let select = if max {
                earlier.ge(&x)?
            } else {
                earlier.le(&x)?
            };
            let earlier_nan = earlier.ne(&earlier)?;
            let active = earlier_nan.where_cond(&x.scalar(1.)?, &select)?;
            let mut shape = vec![1; self.dims().len()];
            shape[dim] = n;
            let valid = self.constant(&ids(n)?.ge_scalar(stride as i64)?.reshape(shape)?)?;
            let take = valid.where_cond(&active, &x.scalar(0.)?)?;
            x = take.where_cond(&earlier, &x)?;
            i = take
                .to_dtype(DType::F64)?
                .where_cond(&i.roll(shift, dim)?, &i)?;
            stride = stride
                .checked_mul(2)
                .ok_or(Error::ShapeElementCountOverflow)?;
        }
        Ok((x, i.to_dtype(DType::I64)?))
    }
    pub fn cummin(&self, dim: usize) -> Result<(Self, Self)> {
        self.cumulative_extreme(dim, false)
    }
    pub fn cummax(&self, dim: usize) -> Result<(Self, Self)> {
        self.cumulative_extreme(dim, true)
    }
    fn extreme_index(&self, dim: usize, keep: bool, max: bool) -> Result<(Self, Self)> {
        let last = self
            .dim(dim)?
            .checked_sub(1)
            .ok_or_else(|| invalid("empty order reduction"))?;
        let (x, i) = self.cumulative_extreme(dim, max)?;
        let at = |t: Self| {
            if keep {
                t.narrow(dim, last, 1)
            } else {
                t.get_on_dim(dim, last)
            }
        };
        Ok((at(x)?, at(i)?))
    }
    pub fn min_with_indices(&self, dim: usize, keep: bool) -> Result<(Self, Self)> {
        self.extreme_index(dim, keep, false)
    }
    pub fn max_with_indices(&self, dim: usize, keep: bool) -> Result<(Self, Self)> {
        self.extreme_index(dim, keep, true)
    }
    pub fn median_with_indices(&self, dim: usize, keep: bool) -> Result<(Self, Self)> {
        let n = self.dim(dim)?;
        if n == 0 {
            return Err(invalid("empty median"));
        }
        let (x, ix) = self.sort_pairs(dim, false, false, None)?;
        let (first, fi) = self.min_with_indices(dim, keep)?;
        let nan = first.ne(&first)?;
        let at = |t: Self| {
            if keep {
                t.narrow(dim, (n - 1) / 2, 1)
            } else {
                t.get_on_dim(dim, (n - 1) / 2)
            }
        };
        let out = nan.where_cond(&first, &at(x)?)?;
        let pos = nan
            .to_dtype(DType::I64)?
            .where_cond(&fi, &at(ix)?.to_dtype(DType::I64)?)?;
        Ok((out, pos))
    }
    pub fn median(&self, dim: usize, keep: bool) -> Result<Self> {
        Ok(self.median_with_indices(dim, keep)?.0)
    }
    pub fn percentile(&self, p: f64, dim: usize, keep: bool) -> Result<Self> {
        self.quantile(p / 100., dim, keep)
    }
    pub fn quantile(&self, q: f64, dim: usize, keep: bool) -> Result<Self> {
        let n = self.dim(dim)?;
        if n == 0 || !(0.0..=1.).contains(&q) {
            return Err(invalid("expected nonempty axis and q between 0 and 1"));
        }
        let x = self.sort(dim, false)?.to_dtype(DType::F64)?;
        let rank = q * ((n - 1) as f64);
        let i = rank as usize;
        let at = |j| {
            if keep {
                x.narrow(dim, j, 1)
            } else {
                x.get_on_dim(dim, j)
            }
        };
        let a = at(i)?;
        let frac = rank.fract();
        let y = if frac == 0. {
            a
        } else {
            let b = at(i + 1)?;
            let sum = a
                .mul(&x.scalar(1. - frac)?)?
                .add(&b.mul(&x.scalar(frac)?)?)?;
            a.eq(&b)?.where_cond(&a, &sum)?
        };
        let last = at(n - 1)?;
        last.ne(&last)?.where_cond(&last, &y)
    }
}
