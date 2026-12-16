//! Multi-axis reductions, joint statistics and scans.
use crate::tensor::Tensor;
use crate::{DType, Storage};
use crate::{Error, Result, Shape};

crate::tensor::ops::define_ops! { Reductions;
    LogSumExp => Tensor::log_sum_exp, Kernel, Fixed(1) -> Tensor [dims] => reduce, axes;
    Sum => Tensor::sum, Kernel, Fixed(1) -> Tensor [dim] => reduce, axis;
    Mean => Tensor::mean, Kernel, Fixed(1) -> Tensor [dim] => reduce, axis;
    Min => Tensor::min, Kernel, Fixed(1) -> Tensor [dim] => reduce, axis;
    Max => Tensor::max, Kernel, Fixed(1) -> Tensor [dim] => reduce, axis;
    Var => Tensor::var, Kernel, Fixed(1) -> Tensor [dim] => reduce, axis;
    Std => Tensor::std, Kernel, Fixed(1) -> Tensor [dim] => reduce, axis;
    VarMean => Tensor::var_mean, Kernel, Fixed(1) -> Pair [dim] => reduce, axis;
    StdMean => Tensor::std_mean, Kernel, Fixed(1) -> Pair [dim] => reduce, axis;
    Prod => Tensor::prod, Kernel, Fixed(1) -> Tensor [dim] => reduce, axis;
    Cumsum => Tensor::cumsum, Kernel, Fixed(1) -> Tensor [dim] => order, axis;
    Cumprod => Tensor::cumprod, Kernel, Fixed(1) -> Tensor [dim] => order, axis;
    Cummin => Tensor::cummin, Kernel, Fixed(1) -> Pair [dim] => order, axis;
    Cummax => Tensor::cummax, Kernel, Fixed(1) -> Pair [dim] => order, axis;
    ArgMin => Tensor::argmin, Kernel, Fixed(1) -> Tensor [dim] => reduce, axis;
    ArgMax => Tensor::argmax, Kernel, Fixed(1) -> Tensor [dim] => reduce, axis;
    SumAll => Tensor::sum_all, Kernel, Fixed(1) -> Tensor [] => reduce, unary;
    SumKeepdim => Tensor::sum_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, axis;
    MinAll => Tensor::min_all, Kernel, Fixed(1) -> Tensor [] => reduce, unary;
    MinKeepdim => Tensor::min_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, axis;
    MaxAll => Tensor::max_all, Kernel, Fixed(1) -> Tensor [] => reduce, unary;
    MaxKeepdim => Tensor::max_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, axis;
    MeanAll => Tensor::mean_all, Kernel, Fixed(1) -> Tensor [] => reduce, unary;
    MeanKeepdim => Tensor::mean_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, axis;
    MeanDims => Tensor::mean_dims, Kernel, Fixed(1) -> Tensor [dims, keepdim] => reduce, axes_keep;
    ArgMinKeepdim => Tensor::argmin_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, axis;
    ArgMaxKeepdim => Tensor::argmax_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, axis;
    ProdAll => Tensor::prod_all, Kernel, Fixed(1) -> Tensor [] => reduce, unary;
    ProdDims => Tensor::prod_dims, Kernel, Fixed(1) -> Tensor [dims, keepdim] => reduce, axes_keep;
    ProdKeepdim => Tensor::prod_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, axis;
    StdDims => Tensor::std_dims, Kernel, Fixed(1) -> Tensor [dims, keepdim, correction] => reduce, stats;
    StdKeepdim => Tensor::std_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, axis;
    StdMeanDims => Tensor::std_mean_dims, Kernel, Fixed(1) -> Pair [dims, keepdim, correction] => reduce, stats;
    StdWithCorrection => Tensor::std_with_correction, Kernel, Fixed(1) -> Tensor [dim, correction] => reduce, correction;
    VarDims => Tensor::var_dims, Kernel, Fixed(1) -> Tensor [dims, keepdim, correction] => reduce, stats;
    VarKeepdim => Tensor::var_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, axis;
    VarMeanDims => Tensor::var_mean_dims, Kernel, Fixed(1) -> Pair [dims, keepdim, correction] => reduce, stats;
    VarWithCorrection => Tensor::var_with_correction, Kernel, Fixed(1) -> Tensor [dim, correction] => reduce, correction;
    LogSumExpDims => Tensor::log_sum_exp_dims, Kernel, Fixed(1) -> Tensor [dims, keepdim] => reduce, axes_keep;
    LogSumExpKeepdim => Tensor::log_sum_exp_keepdim, Kernel, Fixed(1) -> Tensor [dims] => reduce, axes;
}

/// Reduction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceOp {
    Sum,
    Min,
    Max,
    ArgMin,
    ArgMax,
}

#[derive(Clone, Copy)]
pub(crate) enum Aggregate {
    Sum,
    Min,
    Max,
    Product,
    Mean,
    Variance,
    Std,
}

#[derive(Clone, Copy)]
pub(crate) enum Scan {
    Sum,
    Product,
    Min,
    Max,
}

pub(crate) struct Reduction {
    pub op: Aggregate,
    pub width: usize,
    pub count: usize,
    pub correction: usize,
    pub include_mean: bool,
}

// Preserve the contiguous single-axis and global fast paths. A general
// selection streams the complete group directly to its final destination.
macro_rules! reduce_dims {
    ($name:ident, $single:ident, $keep:ident, $all:ident, $op:ident) => {
        #[doc = concat!("Reduce ", stringify!($single), " over signed axes. An empty list preserves the input.")]
        pub fn $name(&self, dims: &[isize], keepdim: bool) -> Result<Self> {
            if dims.is_empty() {
                return Ok(self.clone());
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
            return Ok(self.clone());
        }
        if self.dtype().is_float() && dims.len() == 1 {
            let dim = self.normalize_axis(dims[0])?;
            return if keepdim {
                self.mean_keepdim(dim)
            } else {
                self.mean(dim)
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
            return Ok(self.clone());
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
        let width = match crate::tensor::checked_element_count(&reduced) {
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
        let (values, means) = self.storage().aggregate(&layout, &plan)?;
        let means = means
            .map(|m| Self::from_exact_owned_storage(m, shape.clone()))
            .transpose()?;
        Ok((Self::from_exact_owned_storage(values, shape)?, means))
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
        let (values, indices) = self.storage().scan(self.layout(), dim, op)?;
        let wrap = |storage| Self::from_exact_owned_storage(storage, self.shape().clone());
        Ok((wrap(values)?, indices.map(wrap).transpose()?))
    }
}

impl Tensor {
    fn reduce_dim(&self, dim: usize, keepdim: bool, op: ReduceOp) -> Result<Self> {
        self.dim(dim)?;
        let storage = self.storage();
        let storage = Storage::reduce_dim(storage, self.layout(), dim, keepdim, op)?;
        Self::from_exact_owned_storage(storage, self.shape().clone().reduced(&[dim], keepdim))
    }

    fn reduce_all(&self, op: ReduceOp) -> Result<Self> {
        let storage = self.storage();
        let storage = Storage::reduce_all(storage, self.layout(), op)?;
        Self::from_exact_owned_storage(storage, Shape::from(()))
    }

    pub fn sum_keepdim(&self, dim: usize) -> Result<Self> {
        self.reduce_dim(dim, true, ReduceOp::Sum)
    }

    pub fn sum(&self, dim: usize) -> Result<Self> {
        self.reduce_dim(dim, false, ReduceOp::Sum)
    }

    pub fn sum_all(&self) -> Result<Self> {
        self.reduce_all(ReduceOp::Sum)
    }

    pub fn mean_keepdim(&self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        if self.dtype() == DType::I64 {
            return self.mean_dims(&[dim as isize], true);
        }
        let storage = self.storage();
        let storage = Storage::mean_dim(storage, self.layout(), dim, true)?;
        Self::from_exact_owned_storage(storage, self.shape().clone().reduced(&[dim], true))
    }

    pub fn mean(&self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        if self.dtype() == DType::I64 {
            return self.mean_dims(&[dim as isize], false);
        }
        let storage = self.storage();
        let storage = Storage::mean_dim(storage, self.layout(), dim, false)?;
        Self::from_exact_owned_storage(storage, self.shape().clone().reduced(&[dim], false))
    }

    pub fn mean_all(&self) -> Result<Self> {
        if self.dtype() == DType::I64 {
            return self.mean_dims(&(0..self.rank() as isize).collect::<Vec<_>>(), false);
        }
        let storage = self.storage();
        let storage = Storage::mean_all(storage, self.layout())?;
        Self::from_exact_owned_storage(storage, Shape::from(()))
    }

    /// Computes cumulative sums along one dimension.
    pub fn cumsum(&self, dim: usize) -> Result<Self> {
        if self.rank() == 0 {
            return Ok(self.clone());
        }
        self.dim(dim)?;
        let storage = self.storage();
        let storage = Storage::cumsum(storage, self.layout(), dim)?;
        Self::from_exact_owned_storage(storage, self.shape().clone())
    }

    fn log_sum_exp_dim(&self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        let storage = self.storage();
        let storage = Storage::log_sum_exp(storage, self.layout(), dim)?;
        Self::from_exact_owned_storage(storage, self.shape().clone().reduced(&[dim], false))
    }

    /// Computes a numerically stable log-sum-exp over the listed dimensions.
    /// Dimensions are reduced in descending order and the result removes them.
    pub fn log_sum_exp(&self, dims: &[usize]) -> Result<Self> {
        if dims.is_empty() {
            return Ok(self.clone());
        }
        let mut dims = dims.to_vec();
        dims.sort_unstable();
        dims.dedup();
        for &dim in &dims {
            self.dim(dim)?;
        }
        let mut result = self.clone();
        for dim in dims.into_iter().rev() {
            result = result.log_sum_exp_dim(dim)?;
        }
        Ok(result)
    }

    pub fn min_keepdim(&self, dim: usize) -> Result<Self> {
        self.reduce_dim(dim, true, ReduceOp::Min)
    }

    pub fn min(&self, dim: usize) -> Result<Self> {
        self.reduce_dim(dim, false, ReduceOp::Min)
    }

    pub fn min_all(&self) -> Result<Self> {
        self.reduce_all(ReduceOp::Min)
    }

    pub fn max_keepdim(&self, dim: usize) -> Result<Self> {
        self.reduce_dim(dim, true, ReduceOp::Max)
    }

    pub fn max(&self, dim: usize) -> Result<Self> {
        self.reduce_dim(dim, false, ReduceOp::Max)
    }

    pub fn max_all(&self) -> Result<Self> {
        self.reduce_all(ReduceOp::Max)
    }

    pub fn argmin_keepdim(&self, dim: usize) -> Result<Self> {
        self.reduce_dim(dim, true, ReduceOp::ArgMin)
    }

    pub fn argmin(&self, dim: usize) -> Result<Self> {
        self.reduce_dim(dim, false, ReduceOp::ArgMin)
    }

    pub fn argmax_keepdim(&self, dim: usize) -> Result<Self> {
        self.reduce_dim(dim, true, ReduceOp::ArgMax)
    }

    pub fn argmax(&self, dim: usize) -> Result<Self> {
        self.reduce_dim(dim, false, ReduceOp::ArgMax)
    }

    pub fn var_keepdim(&self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        if self.dtype() == DType::I64 {
            return self.var_dims(&[dim as isize], true, 1);
        }
        let storage = self.storage();
        let storage = Storage::var_dim(storage, self.layout(), dim, true)?;
        Self::from_exact_owned_storage(storage, self.shape().clone().reduced(&[dim], true))
    }

    pub fn var(&self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        if self.dtype() == DType::I64 {
            return self.var_dims(&[dim as isize], false, 1);
        }
        let storage = self.storage();
        let storage = Storage::var_dim(storage, self.layout(), dim, false)?;
        Self::from_exact_owned_storage(storage, self.shape().clone().reduced(&[dim], false))
    }
}
