//! Multi-axis reductions, joint statistics and scans.
use crate::Result;
use crate::tensor::Tensor;
use crate::{OpId, OpParams};

crate::tensor::ops::define_ops! { Reductions;
    LogSumExp => Tensor::log_sum_exp, Kernel, Fixed(1) -> Tensor [dims] => reduce, Planned(empty_axes_identity);
    Sum => Tensor::sum, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned;
    Mean => Tensor::mean, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned;
    Min => Tensor::min, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned;
    Max => Tensor::max, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned;
    Var => Tensor::var, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned;
    Std => Tensor::std, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned;
    VarMean => Tensor::var_mean, Kernel, Fixed(1) -> Pair [dim] => reduce, Planned;
    StdMean => Tensor::std_mean, Kernel, Fixed(1) -> Pair [dim] => reduce, Planned;
    Prod => Tensor::prod, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned;
    Cumsum => Tensor::cumsum, Kernel, Fixed(1) -> Tensor [dim] => order, Axis(scalar_identity);
    Cumprod => Tensor::cumprod, Kernel, Fixed(1) -> Tensor [dim] => order, Axis;
    Cummin => Tensor::cummin, Kernel, Fixed(1) -> Pair [dim] => order, Axis;
    Cummax => Tensor::cummax, Kernel, Fixed(1) -> Pair [dim] => order, Axis;
    ArgMin => Tensor::argmin, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned;
    ArgMax => Tensor::argmax, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned;
    SumAll => Tensor::sum_all, Kernel, Fixed(1) -> Tensor [] => reduce, Planned;
    SumKeepdim => Tensor::sum_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned;
    MinAll => Tensor::min_all, Kernel, Fixed(1) -> Tensor [] => reduce, Planned;
    MinKeepdim => Tensor::min_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned;
    MaxAll => Tensor::max_all, Kernel, Fixed(1) -> Tensor [] => reduce, Planned;
    MaxKeepdim => Tensor::max_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned;
    MeanAll => Tensor::mean_all, Kernel, Fixed(1) -> Tensor [] => reduce, Planned;
    MeanKeepdim => Tensor::mean_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned;
    SumDims => Tensor::sum_dims, Kernel, Fixed(1) -> Tensor [dims, keepdim] => reduce, Planned(empty_axes_identity);
    MinDims => Tensor::min_dims, Kernel, Fixed(1) -> Tensor [dims, keepdim] => reduce, Planned(empty_axes_identity);
    MaxDims => Tensor::max_dims, Kernel, Fixed(1) -> Tensor [dims, keepdim] => reduce, Planned(empty_axes_identity);
    MeanDims => Tensor::mean_dims, Kernel, Fixed(1) -> Tensor [dims, keepdim] => reduce, Planned(empty_axes_identity);
    ArgMinKeepdim => Tensor::argmin_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned;
    ArgMaxKeepdim => Tensor::argmax_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned;
    ProdAll => Tensor::prod_all, Kernel, Fixed(1) -> Tensor [] => reduce, Planned(empty_axes_identity);
    ProdDims => Tensor::prod_dims, Kernel, Fixed(1) -> Tensor [dims, keepdim] => reduce, Planned(empty_axes_identity);
    ProdKeepdim => Tensor::prod_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned;
    StdDims => Tensor::std_dims, Kernel, Fixed(1) -> Tensor [dims, keepdim, correction] => reduce, Planned;
    StdKeepdim => Tensor::std_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned;
    StdMeanDims => Tensor::std_mean_dims, Kernel, Fixed(1) -> Pair [dims, keepdim, correction] => reduce, Planned;
    StdWithCorrection => Tensor::std_with_correction, Kernel, Fixed(1) -> Tensor [dim, correction] => reduce, Planned;
    VarDims => Tensor::var_dims, Kernel, Fixed(1) -> Tensor [dims, keepdim, correction] => reduce, Planned;
    VarKeepdim => Tensor::var_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned;
    VarMeanDims => Tensor::var_mean_dims, Kernel, Fixed(1) -> Pair [dims, keepdim, correction] => reduce, Planned;
    VarWithCorrection => Tensor::var_with_correction, Kernel, Fixed(1) -> Tensor [dim, correction] => reduce, Planned;
    LogSumExpDims => Tensor::log_sum_exp_dims, Kernel, Fixed(1) -> Tensor [dims, keepdim] => reduce, Planned(empty_axes_identity);
    LogSumExpKeepdim => Tensor::log_sum_exp_keepdim, Kernel, Fixed(1) -> Tensor [dims] => reduce, Planned(empty_axes_identity);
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

impl Tensor {
    /// Computes a numerically stable log-sum-exp over the listed dimensions.
    /// Dimensions are reduced in descending order and the result removes them.
    pub fn log_sum_exp(&self, dims: &[usize]) -> Result<Self> {
        for &dim in dims {
            self.dim(dim)?;
        }
        Self::apply_one(
            OpId::LogSumExp,
            &[self],
            &OpParams::Dims(dims.iter().map(|&i| i as isize).collect()),
        )
    }
    pub fn sum(&self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        Self::apply_one(OpId::Sum, &[self], &OpParams::Dim(dim as isize))
    }
    pub fn mean(&self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        Self::apply_one(OpId::Mean, &[self], &OpParams::Dim(dim as isize))
    }
    pub fn min(&self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        Self::apply_one(OpId::Min, &[self], &OpParams::Dim(dim as isize))
    }
    pub fn max(&self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        Self::apply_one(OpId::Max, &[self], &OpParams::Dim(dim as isize))
    }
    pub fn var(&self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        Self::apply_one(OpId::Var, &[self], &OpParams::Dim(dim as isize))
    }
    /// Sample standard deviation (correction = 1).
    pub fn std(&self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        Self::apply_one(OpId::Std, &[self], &OpParams::Dim(dim as isize))
    }
    /// Return (sample variance, mean) using one pass over each group.
    pub fn var_mean(&self, dim: usize) -> Result<(Self, Self)> {
        self.dim(dim)?;
        Self::apply_pair(OpId::VarMean, &[self], &OpParams::Dim(dim as isize))
    }
    /// Return (sample standard deviation, mean) using one pass over each group.
    pub fn std_mean(&self, dim: usize) -> Result<(Self, Self)> {
        self.dim(dim)?;
        Self::apply_pair(OpId::StdMean, &[self], &OpParams::Dim(dim as isize))
    }
    /// Product in the input dtype. Integer arithmetic wraps. Empty products equal one.
    pub fn prod(&self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        Self::apply_one(OpId::Prod, &[self], &OpParams::Dim(dim as isize))
    }
    /// Computes cumulative sums along one dimension.
    pub fn cumsum(&self, dim: usize) -> Result<Self> {
        if self.rank() != 0 {
            self.dim(dim)?;
        }
        Self::apply_one(OpId::Cumsum, &[self], &OpParams::Dim(dim as isize))
    }
    /// Cumulative product along a single axis in the input dtype.
    pub fn cumprod(&self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        Self::apply_one(OpId::Cumprod, &[self], &OpParams::Dim(dim as isize))
    }
    /// Return prefix minima and first matching I64 indices. The first NaN wins.
    pub fn cummin(&self, dim: usize) -> Result<(Self, Self)> {
        self.dim(dim)?;
        Self::apply_pair(OpId::Cummin, &[self], &OpParams::Dim(dim as isize))
    }
    /// Return prefix maxima and first matching I64 indices. The first NaN wins.
    pub fn cummax(&self, dim: usize) -> Result<(Self, Self)> {
        self.dim(dim)?;
        Self::apply_pair(OpId::Cummax, &[self], &OpParams::Dim(dim as isize))
    }
    pub fn argmin(&self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        Self::apply_one(OpId::ArgMin, &[self], &OpParams::Dim(dim as isize))
    }
    pub fn argmax(&self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        Self::apply_one(OpId::ArgMax, &[self], &OpParams::Dim(dim as isize))
    }
    pub fn sum_all(&self) -> Result<Self> {
        Self::apply_one(OpId::SumAll, &[self], &OpParams::None)
    }
    pub fn sum_keepdim(&self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        Self::apply_one(OpId::SumKeepdim, &[self], &OpParams::Dim(dim as isize))
    }
    pub fn min_all(&self) -> Result<Self> {
        Self::apply_one(OpId::MinAll, &[self], &OpParams::None)
    }
    pub fn min_keepdim(&self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        Self::apply_one(OpId::MinKeepdim, &[self], &OpParams::Dim(dim as isize))
    }
    pub fn max_all(&self) -> Result<Self> {
        Self::apply_one(OpId::MaxAll, &[self], &OpParams::None)
    }
    pub fn max_keepdim(&self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        Self::apply_one(OpId::MaxKeepdim, &[self], &OpParams::Dim(dim as isize))
    }
    pub fn mean_all(&self) -> Result<Self> {
        Self::apply_one(OpId::MeanAll, &[self], &OpParams::None)
    }
    pub fn mean_keepdim(&self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        Self::apply_one(OpId::MeanKeepdim, &[self], &OpParams::Dim(dim as isize))
    }
    /// Reduce over signed axes. An empty list preserves the input.
    pub fn sum_dims(&self, dims: &[isize], keepdim: bool) -> Result<Self> {
        Self::apply_one(
            OpId::SumDims,
            &[self],
            &OpParams::DimsKeep {
                dims: dims.to_vec(),
                keepdim,
            },
        )
    }
    /// Reduce over signed axes. An empty list preserves the input.
    pub fn min_dims(&self, dims: &[isize], keepdim: bool) -> Result<Self> {
        Self::apply_one(
            OpId::MinDims,
            &[self],
            &OpParams::DimsKeep {
                dims: dims.to_vec(),
                keepdim,
            },
        )
    }
    /// Reduce over signed axes. An empty list preserves the input.
    pub fn max_dims(&self, dims: &[isize], keepdim: bool) -> Result<Self> {
        Self::apply_one(
            OpId::MaxDims,
            &[self],
            &OpParams::DimsKeep {
                dims: dims.to_vec(),
                keepdim,
            },
        )
    }
    /// Compute a mean over the complete group, rounding only once.
    pub fn mean_dims(&self, dims: &[isize], keepdim: bool) -> Result<Self> {
        Self::apply_one(
            OpId::MeanDims,
            &[self],
            &OpParams::DimsKeep {
                dims: dims.to_vec(),
                keepdim,
            },
        )
    }
    pub fn argmin_keepdim(&self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        Self::apply_one(OpId::ArgMinKeepdim, &[self], &OpParams::Dim(dim as isize))
    }
    pub fn argmax_keepdim(&self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        Self::apply_one(OpId::ArgMaxKeepdim, &[self], &OpParams::Dim(dim as isize))
    }
    pub fn prod_all(&self) -> Result<Self> {
        Self::apply_one(OpId::ProdAll, &[self], &OpParams::None)
    }
    pub fn prod_dims(&self, dims: &[isize], keepdim: bool) -> Result<Self> {
        Self::apply_one(
            OpId::ProdDims,
            &[self],
            &OpParams::DimsKeep {
                dims: dims.to_vec(),
                keepdim,
            },
        )
    }
    pub fn prod_keepdim(&self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        Self::apply_one(OpId::ProdKeepdim, &[self], &OpParams::Dim(dim as isize))
    }
    pub fn std_dims(&self, dims: &[isize], keepdim: bool, correction: usize) -> Result<Self> {
        Self::apply_one(
            OpId::StdDims,
            &[self],
            &OpParams::Stats {
                dims: dims.to_vec(),
                keepdim,
                correction,
            },
        )
    }
    pub fn std_keepdim(&self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        Self::apply_one(OpId::StdKeepdim, &[self], &OpParams::Dim(dim as isize))
    }
    pub fn std_mean_dims(
        &self,
        dims: &[isize],
        keepdim: bool,
        correction: usize,
    ) -> Result<(Self, Self)> {
        Self::apply_pair(
            OpId::StdMeanDims,
            &[self],
            &OpParams::Stats {
                dims: dims.to_vec(),
                keepdim,
                correction,
            },
        )
    }
    pub fn std_with_correction(&self, dim: usize, correction: usize) -> Result<Self> {
        self.dim(dim)?;
        Self::apply_one(
            OpId::StdWithCorrection,
            &[self],
            &OpParams::Correction {
                dim: dim as isize,
                correction,
            },
        )
    }
    pub fn var_dims(&self, dims: &[isize], keepdim: bool, correction: usize) -> Result<Self> {
        Self::apply_one(
            OpId::VarDims,
            &[self],
            &OpParams::Stats {
                dims: dims.to_vec(),
                keepdim,
                correction,
            },
        )
    }
    pub fn var_keepdim(&self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        Self::apply_one(OpId::VarKeepdim, &[self], &OpParams::Dim(dim as isize))
    }
    pub fn var_mean_dims(
        &self,
        dims: &[isize],
        keepdim: bool,
        correction: usize,
    ) -> Result<(Self, Self)> {
        Self::apply_pair(
            OpId::VarMeanDims,
            &[self],
            &OpParams::Stats {
                dims: dims.to_vec(),
                keepdim,
                correction,
            },
        )
    }
    /// Variance with denominator `group_size - correction`.
    pub fn var_with_correction(&self, dim: usize, correction: usize) -> Result<Self> {
        self.dim(dim)?;
        Self::apply_one(
            OpId::VarWithCorrection,
            &[self],
            &OpParams::Correction {
                dim: dim as isize,
                correction,
            },
        )
    }
    /// Signed axes for log-sum-exp. Repeated axes are coalesced.
    pub fn log_sum_exp_dims(&self, dims: &[isize], keepdim: bool) -> Result<Self> {
        Self::apply_one(
            OpId::LogSumExpDims,
            &[self],
            &OpParams::DimsKeep {
                dims: dims.to_vec(),
                keepdim,
            },
        )
    }
    /// Like [`Tensor::log_sum_exp`] but retain the reduced axes at length one.
    pub fn log_sum_exp_keepdim(&self, dims: &[usize]) -> Result<Self> {
        for &dim in dims {
            self.dim(dim)?;
        }
        Self::apply_one(
            OpId::LogSumExpKeepdim,
            &[self],
            &OpParams::Dims(dims.iter().map(|&i| i as isize).collect()),
        )
    }
}
