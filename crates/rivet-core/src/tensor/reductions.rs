//! Multi-axis reductions, joint statistics and scans.
use super::Tensor;
#[cfg(feature = "autograd")]
use crate::autograd::precision;
use crate::cpu_backend::reductions::{Aggregate, Reduction, Scan};
use crate::{Error, Result, Shape, Storage};

// Preserve the contiguous single-axis and global fast paths. A general
// selection streams the complete group directly to its final destination.
macro_rules! reduce_dims {
    ($name:ident, $single:ident, $keep:ident, $all:ident, $op:ident) => {
        #[doc = concat!("Reduce ", stringify!($single), " over signed axes. An empty list preserves the input.")]
        pub fn $name(&self, dims: &[isize], keepdim: bool) -> Result<Self> {
            if dims.is_empty() {
                return Ok(self.untracked_alias());
            }
            if dims.len() == 1 {
                let dim = self.normalize_axis(dims[0])?;
                return if keepdim { self.$keep(dim) } else { self.$single(dim) };
            }
            if dims.len() == self.rank() {
                self.normalize_axes(dims)?;
                let output = self.$all()?;
                return if keepdim { output.view(vec![1; self.rank()]) } else { Ok(output) };
            }
            self.aggregate_dims(dims, keepdim, Aggregate::$op, 0, false).map(|p| p.0)
        }
    };
}

impl Tensor {
    reduce_dims!(sum_dims, sum, sum_keepdim, sum_all, Sum);
    reduce_dims!(min_dims, min, min_keepdim, min_all, Min);
    reduce_dims!(max_dims, max, max_keepdim, max_all, Max);

    /// Compute a mean over the complete group, rounding only once.
    pub fn mean_dims(&self, dims: &[isize], keepdim: bool) -> Result<Self> {
        if dims.is_empty() {
            return Ok(self.untracked_alias());
        }
        if self.dtype().is_float() && dims.len() == 1 {
            let dim = self.normalize_axis(dims[0])?;
            return if keepdim {
                self.mean_keepdim(dim)
            } else {
                self.mean(dim)
            };
        }
        if self.device().is_cuda() && dims.len() == self.rank() {
            self.normalize_axes(dims)?;
            let out = self.mean_all()?;
            return if keepdim {
                out.view(vec![1; self.rank()])
            } else {
                Ok(out)
            };
        }
        self.aggregate_dims(dims, keepdim, Aggregate::Mean, 0, false)
            .map(|p| p.0)
    }

    /// Like [`Tensor::log_sum_exp`] but retain the reduced axes at length one.
    pub fn log_sum_exp_keepdim(&self, dims: &[usize]) -> Result<Self> {
        let result = self.log_sum_exp(dims)?;
        if dims.is_empty() {
            return Ok(result);
        }
        let mut shape = self.dims().to_vec();
        for &axis in dims {
            shape[axis] = 1;
        }
        result.view(shape)
    }

    /// Signed axes for log-sum-exp. Repeated axes are coalesced.
    pub fn log_sum_exp_dims(&self, dims: &[isize], keepdim: bool) -> Result<Self> {
        let axes = dims
            .iter()
            .map(|&dim| self.normalize_axis(dim))
            .collect::<Result<Vec<_>>>()?;
        if keepdim {
            self.log_sum_exp_keepdim(&axes)
        } else {
            self.log_sum_exp(&axes)
        }
    }

    /// Product in the input dtype. Integer arithmetic wraps. Empty products equal one.
    pub fn prod(&self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        self.prod_dims(&[dim as isize], false)
    }

    pub fn prod_keepdim(&self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        self.prod_dims(&[dim as isize], true)
    }

    pub fn prod_all(&self) -> Result<Self> {
        self.prod_dims(&(0..self.rank() as isize).collect::<Vec<_>>(), false)
    }

    pub fn prod_dims(&self, dims: &[isize], keepdim: bool) -> Result<Self> {
        if dims.is_empty() {
            return Ok(self.untracked_alias());
        }
        self.aggregate_dims(dims, keepdim, Aggregate::Product, 0, false)
            .map(|p| p.0)
    }

    /// Variance with denominator `group_size - correction`.
    pub fn var_with_correction(&self, dim: usize, correction: usize) -> Result<Self> {
        self.dim(dim)?;
        self.var_dims(&[dim as isize], false, correction)
    }

    pub fn var_dims(&self, dims: &[isize], keepdim: bool, correction: usize) -> Result<Self> {
        self.aggregate_dims(dims, keepdim, Aggregate::Variance, correction, false)
            .map(|p| p.0)
    }

    /// Sample standard deviation (correction = 1).
    pub fn std(&self, dim: usize) -> Result<Self> {
        self.std_with_correction(dim, 1)
    }

    pub fn std_keepdim(&self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        self.std_dims(&[dim as isize], true, 1)
    }

    pub fn std_with_correction(&self, dim: usize, correction: usize) -> Result<Self> {
        self.dim(dim)?;
        self.std_dims(&[dim as isize], false, correction)
    }

    pub fn std_dims(&self, dims: &[isize], keepdim: bool, correction: usize) -> Result<Self> {
        self.aggregate_dims(dims, keepdim, Aggregate::Std, correction, false)
            .map(|p| p.0)
    }

    /// Return (sample variance, mean) using one pass over each group.
    pub fn var_mean(&self, dim: usize) -> Result<(Self, Self)> {
        self.dim(dim)?;
        self.var_mean_dims(&[dim as isize], false, 1)
    }

    pub fn var_mean_dims(
        &self,
        dims: &[isize],
        keepdim: bool,
        correction: usize,
    ) -> Result<(Self, Self)> {
        let (var, mean) =
            self.aggregate_dims(dims, keepdim, Aggregate::Variance, correction, true)?;
        Ok((var, mean.expect("joint variance requested a mean")))
    }

    /// Return (sample standard deviation, mean) using one pass over each group.
    pub fn std_mean(&self, dim: usize) -> Result<(Self, Self)> {
        self.dim(dim)?;
        self.std_mean_dims(&[dim as isize], false, 1)
    }

    pub fn std_mean_dims(
        &self,
        dims: &[isize],
        keepdim: bool,
        correction: usize,
    ) -> Result<(Self, Self)> {
        let (std, mean) = self.aggregate_dims(dims, keepdim, Aggregate::Std, correction, true)?;
        Ok((
            std,
            mean.expect("joint standard deviation requested a mean"),
        ))
    }

    fn aggregate_dims(
        &self,
        dims: &[isize],
        keepdim: bool,
        op: Aggregate,
        correction: usize,
        include_mean: bool,
    ) -> Result<(Self, Option<Self>)> {
        #[cfg(feature = "autograd")]
        if precision::promote(self) {
            return precision::full(self)?.aggregate_dims(
                dims,
                keepdim,
                op,
                correction,
                include_mean,
            );
        }
        let mut axes = self.normalize_axes(dims)?;
        axes.sort_unstable();
        let mut selected = vec![false; self.rank()];
        let mut reduced = Vec::with_capacity(axes.len());
        for &axis in &axes {
            selected[axis] = true;
            reduced.push(self.dims()[axis]);
        }
        let mut order = Vec::with_capacity(self.rank());
        let mut shape = Vec::with_capacity(self.rank());
        for (axis, &size) in self.dims().iter().enumerate() {
            if !selected[axis] {
                order.push(axis);
                shape.push(size);
            } else if keepdim {
                shape.push(1);
            }
        }
        let shape = Shape::from(shape);
        let count = shape.checked_elem_count()?;
        // An overflowing product on inactive axes of an empty view is
        // never traversed. Keep empty-group validation for zero axes.
        let width = match crate::shape::checked_element_count(&reduced) {
            Err(Error::ShapeElementCountOverflow) if count == 0 => usize::MAX,
            result => result?,
        };
        let name = match op {
            Aggregate::Sum => "sum",
            Aggregate::Min => "min",
            Aggregate::Max => "max",
            Aggregate::Product => "prod",
            Aggregate::Mean => "mean",
            Aggregate::Variance => "var",
            Aggregate::Std => "std",
        };
        if width == 0 && !matches!(op, Aggregate::Product | Aggregate::Sum) {
            let dim = axes
                .iter()
                .copied()
                .find(|&dim| self.dims()[dim] == 0)
                .expect("zero-length group");
            return Err(Error::EmptyReduction { op: name, dim });
        }
        if matches!(op, Aggregate::Variance | Aggregate::Std) && width <= correction {
            return Err(Error::InvalidReduction {
                op: name,
                dim: axes.first().copied().unwrap_or(0),
                minimum: correction.saturating_add(1),
                actual: width,
            });
        }
        if self.device().is_cuda()
            && matches!(
                op,
                Aggregate::Variance | Aggregate::Std | Aggregate::Product
            )
        {
            let dtype = self.dtype();
            let mut rows = self
                .permute(&[order.as_slice(), axes.as_slice()].concat())?
                .reshape([count, width])?;
            if matches!(op, Aggregate::Product) {
                if width == 0 {
                    let empty = rows.sum(1)?.add_scalar(1f64)?;
                    return Ok((empty.reshape(shape)?, None));
                }
                // Pairwise reduction keeps zero factors in the differentiation graph.
                let mut size = width;
                while size > 1 {
                    let half = size / 2;
                    let paired = rows.narrow(1, 0, half)?.mul(&rows.narrow(1, half, half)?)?;
                    rows = if size % 2 == 0 {
                        paired
                    } else {
                        Self::cat(&[&paired, &rows.narrow(1, size - 1, 1)?], 1)?
                    };
                    size = size.div_ceil(2);
                }
                return Ok((rows.reshape(shape)?, None));
            }
            let rows = rows.to_dtype(crate::DType::F64)?;
            let origin = rows.narrow(1, 0, 1)?;
            let shifted = rows.broadcast_sub(&origin)?;
            let average = shifted.mean_keepdim(1)?;
            let centered = shifted.broadcast_sub(&average)?;
            let variance = centered
                .square()?
                .sum(1)?
                .div_scalar((width - correction) as f64)?;
            let value = if matches!(op, Aggregate::Std) {
                let zero = variance.eq_scalar(0f64)?;
                let safe = zero.where_cond(&variance.ones_like()?, &variance)?;
                zero.where_cond(&variance.zeros_like()?, &safe.sqrt()?)?
            } else {
                variance
            };
            let means = if include_mean {
                Some(average.add(&origin)?.to_dtype(dtype)?.reshape(&shape)?)
            } else {
                None
            };
            return Ok((value.to_dtype(dtype)?.reshape(shape)?, means));
        }
        // Reorder the layout only. Reading this view in logical order visits
        // the complete group for each output element before advancing.
        order.extend_from_slice(&axes);
        let layout = self.layout().permute(&order)?;
        let plan = Reduction {
            op,
            width,
            count,
            correction,
            include_mean,
        };
        let (values, means) = match self.storage() {
            Storage::Cpu(storage) => {
                let (values, means) = storage.aggregate(&layout, &plan)?;
                (Storage::Cpu(values), means.map(Storage::Cpu))
            }
            #[cfg(feature = "nvidia-cuda")]
            Storage::Cuda(storage) => {
                let operation = match op {
                    Aggregate::Sum => crate::BackendOp::Sum,
                    Aggregate::Mean => crate::BackendOp::Mean,
                    Aggregate::Min => crate::BackendOp::Min,
                    Aggregate::Max => crate::BackendOp::Max,
                    _ => return Err(Error::UnsupportedBackendOperation { op: name }),
                };
                // The trailing axes form one row, so ties share a single
                // reduction over all selected axes, including strided views.
                let result = storage.reduce_groups(&layout, operation, count, width)?;
                (Storage::Cuda(result), None)
            }
        };
        let means = means
            .map(|m| Self::from_exact_owned_storage(m, shape.clone()))
            .transpose()?;
        let values = Self::from_exact_owned_storage(values, shape)?;
        #[cfg(feature = "autograd")]
        let values = match op {
            Aggregate::Sum => values.record_reduction(self, &axes, None)?,
            Aggregate::Mean => values.record_reduction(self, &axes, Some(width))?,
            Aggregate::Min | Aggregate::Max => values.record_extreme(self, &axes)?,
            Aggregate::Product | Aggregate::Variance | Aggregate::Std => {
                values.record_statistic(self, &axes, op, width, correction)?
            }
        };
        #[cfg(feature = "autograd")]
        let means = means
            .map(|mean| mean.record_reduction(self, &axes, Some(width)))
            .transpose()?;
        Ok((values, means))
    }

    pub(super) fn cuda_prefix(&self, dim: usize, product: bool) -> Result<Self> {
        let width = self.dim(dim)?;
        let mut output = self.force_contiguous()?;
        let mut step = 1;
        while step < width && self.elem_count() != 0 {
            let a = output.narrow(dim, 0, width - step)?;
            let b = output.narrow(dim, step, width - step)?;
            let combined = if product { a.mul(&b)? } else { a.add(&b)? };
            output = Self::cat(&[&output.narrow(dim, 0, step)?, &combined], dim)?;
            step = step
                .checked_mul(2)
                .ok_or(Error::ShapeElementCountOverflow)?;
        }
        Ok(output)
    }

    /// Cumulative product along a single axis in the input dtype.
    pub fn cumprod(&self, dim: usize) -> Result<Self> {
        self.scan_dim(dim, Scan::Product).map(|p| p.0)
    }

    /// Return prefix minima and first matching I64 indices. The first NaN wins.
    pub fn cummin(&self, dim: usize) -> Result<(Self, Self)> {
        let (values, indices) = self.scan_dim(dim, Scan::Min)?;
        Ok((values, indices.expect("cummin returns indices")))
    }

    /// Return prefix maxima and first matching I64 indices. The first NaN wins.
    pub fn cummax(&self, dim: usize) -> Result<(Self, Self)> {
        let (values, indices) = self.scan_dim(dim, Scan::Max)?;
        Ok((values, indices.expect("cummax returns indices")))
    }

    fn scan_dim(&self, dim: usize, op: Scan) -> Result<(Self, Option<Self>)> {
        self.dim(dim)?;
        if self.device().is_cuda() {
            if matches!(op, Scan::Product) {
                return Ok((self.cuda_prefix(dim, true)?, None));
            }
            let width = self.dims()[dim];
            let mut shape = vec![1; self.rank()];
            shape[dim] = width;
            let mut ids = Self::arange(0i64, width as i64, self.device())?
                .reshape(shape)?
                .broadcast_as(self.shape())?;
            let mut values = self.clone();
            let mut step = 1;
            while step < width && self.elem_count() != 0 {
                let earlier = values.narrow(dim, 0, width - step)?;
                let later = values.narrow(dim, step, width - step)?;
                let wins = if matches!(op, Scan::Min) {
                    later.lt(&earlier)?
                } else {
                    later.gt(&earlier)?
                };
                let wins = wins
                    .logical_or(&later.is_nan()?)?
                    .logical_and(&earlier.is_nan()?.logical_not()?)?;
                let selected = wins.where_cond(&later, &earlier)?;
                values = Self::cat(&[&values.narrow(dim, 0, step)?, &selected], dim)?;
                let chosen = wins.where_cond(
                    &ids.narrow(dim, step, width - step)?,
                    &ids.narrow(dim, 0, width - step)?,
                )?;
                ids = Self::cat(&[&ids.narrow(dim, 0, step)?, &chosen], dim)?;
                step = step
                    .checked_mul(2)
                    .ok_or(Error::ShapeElementCountOverflow)?;
            }
            return Ok((values, Some(ids)));
        }
        let (values, indices) = {
            let storage = self.storage().cpu()?;
            storage.scan(self.layout(), dim, op)?
        };
        let wrap =
            |storage| Self::from_exact_owned_storage(Storage::Cpu(storage), self.shape().clone());
        let values = wrap(values)?;
        let indices = indices.map(wrap).transpose()?;
        #[cfg(feature = "autograd")]
        let values = match op {
            Scan::Product => values.record_cumprod(self, dim)?,
            Scan::Min | Scan::Max => values.record_index(self, || {
                let positions = indices.as_ref().expect("prefix extrema return indices");
                Ok(crate::autograd::IndexRule::Gather {
                    input: self.shape().clone(),
                    indexes: positions.save_value(if matches!(op, Scan::Min) {
                        "cummin"
                    } else {
                        "cummax"
                    })?,
                    dim,
                })
            })?,
            Scan::Sum => unreachable!("cumsum has a dedicated wrapper"),
        };
        Ok((values, indices))
    }
}
