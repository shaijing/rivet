//! Multi-axis reductions, joint statistics and scans.
use crate::Result;
use crate::tensor::Tensor;
use crate::{OpId, OpParams};

crate::tensor::ops::define_ops! { Reductions;
    /// Computes a numerically stable log-sum-exp over the listed dimensions.
    /// Dimensions are reduced in descending order and the result removes them.
    1: LogSumExp => Tensor::log_sum_exp, Kernel, Fixed(1) -> Tensor [dims] => reduce, Planned(empty_axes_identity), auto;
    28: Sum => Tensor::sum, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned, auto;
    62: Mean => Tensor::mean, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned, auto;
    63: Min => Tensor::min, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned, auto;
    64: Max => Tensor::max, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned, auto;
    65: Var => Tensor::var, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned, auto;
    /// Sample standard deviation (correction = 1).
    66: Std => Tensor::std, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned, auto;
    /// Return (sample variance, mean) using one pass over each group.
    67: VarMean => Tensor::var_mean, Kernel, Fixed(1) -> Pair [dim] => reduce, Planned, auto;
    /// Return (sample standard deviation, mean) using one pass over each group.
    68: StdMean => Tensor::std_mean, Kernel, Fixed(1) -> Pair [dim] => reduce, Planned, auto;
    /// Product in the input dtype. Integer arithmetic wraps. Empty products equal one.
    69: Prod => Tensor::prod, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned, auto;
    70: Cumsum => Tensor::cumsum, Kernel, Fixed(1) -> Tensor [dim] => order, Axis(scalar_identity);
    /// Cumulative product along a single axis in the input dtype.
    71: Cumprod => Tensor::cumprod, Kernel, Fixed(1) -> Tensor [dim] => order, Axis, auto;
    /// Return prefix minima and first matching I64 indices. The first NaN wins.
    72: Cummin => Tensor::cummin, Kernel, Fixed(1) -> Pair [dim] => order, Axis, auto;
    /// Return prefix maxima and first matching I64 indices. The first NaN wins.
    73: Cummax => Tensor::cummax, Kernel, Fixed(1) -> Pair [dim] => order, Axis, auto;
    223: ArgMin => Tensor::argmin, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned, auto;
    224: ArgMax => Tensor::argmax, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned, auto;
    249: SumAll => Tensor::sum_all, Kernel, Fixed(1) -> Tensor [] => reduce, Planned, auto;
    250: SumKeepdim => Tensor::sum_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned, auto;
    251: MinAll => Tensor::min_all, Kernel, Fixed(1) -> Tensor [] => reduce, Planned, auto;
    252: MinKeepdim => Tensor::min_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned, auto;
    253: MaxAll => Tensor::max_all, Kernel, Fixed(1) -> Tensor [] => reduce, Planned, auto;
    254: MaxKeepdim => Tensor::max_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned, auto;
    255: MeanAll => Tensor::mean_all, Kernel, Fixed(1) -> Tensor [] => reduce, Planned, auto;
    256: MeanKeepdim => Tensor::mean_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned, auto;
    /// Reduce over signed axes. An empty list preserves the input.
    360: SumDims => Tensor::sum_dims, Kernel, Fixed(1) -> Tensor [dims, keepdim] => reduce, Planned(empty_axes_identity), auto;
    /// Reduce over signed axes. An empty list preserves the input.
    361: MinDims => Tensor::min_dims, Kernel, Fixed(1) -> Tensor [dims, keepdim] => reduce, Planned(empty_axes_identity), auto;
    /// Reduce over signed axes. An empty list preserves the input.
    362: MaxDims => Tensor::max_dims, Kernel, Fixed(1) -> Tensor [dims, keepdim] => reduce, Planned(empty_axes_identity), auto;
    /// Compute a mean over the complete group, rounding only once.
    257: MeanDims => Tensor::mean_dims, Kernel, Fixed(1) -> Tensor [dims, keepdim] => reduce, Planned(empty_axes_identity), auto;
    258: ArgMinKeepdim => Tensor::argmin_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned, auto;
    259: ArgMaxKeepdim => Tensor::argmax_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned, auto;
    260: ProdAll => Tensor::prod_all, Kernel, Fixed(1) -> Tensor [] => reduce, Planned(empty_axes_identity), auto;
    261: ProdDims => Tensor::prod_dims, Kernel, Fixed(1) -> Tensor [dims, keepdim] => reduce, Planned(empty_axes_identity), auto;
    262: ProdKeepdim => Tensor::prod_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned, auto;
    263: StdDims => Tensor::std_dims, Kernel, Fixed(1) -> Tensor [dims, keepdim, correction] => reduce, Planned, auto;
    264: StdKeepdim => Tensor::std_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned, auto;
    265: StdMeanDims => Tensor::std_mean_dims, Kernel, Fixed(1) -> Pair [dims, keepdim, correction] => reduce, Planned, auto;
    266: StdWithCorrection => Tensor::std_with_correction, Kernel, Fixed(1) -> Tensor [dim, correction] => reduce, Planned, auto;
    267: VarDims => Tensor::var_dims, Kernel, Fixed(1) -> Tensor [dims, keepdim, correction] => reduce, Planned, auto;
    268: VarKeepdim => Tensor::var_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, Planned, auto;
    269: VarMeanDims => Tensor::var_mean_dims, Kernel, Fixed(1) -> Pair [dims, keepdim, correction] => reduce, Planned, auto;
    /// Variance with denominator `group_size - correction`.
    270: VarWithCorrection => Tensor::var_with_correction, Kernel, Fixed(1) -> Tensor [dim, correction] => reduce, Planned, auto;
    /// Signed axes for log-sum-exp. Repeated axes are coalesced.
    319: LogSumExpDims => Tensor::log_sum_exp_dims, Kernel, Fixed(1) -> Tensor [dims, keepdim] => reduce, Planned(empty_axes_identity), auto;
    /// Like [`Tensor::log_sum_exp`] but retain the reduced axes at length one.
    320: LogSumExpKeepdim => Tensor::log_sum_exp_keepdim, Kernel, Fixed(1) -> Tensor [dims] => reduce, Planned(empty_axes_identity), auto;
}

super::definition::op_enum! {
    /// Reduction.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum ReduceOp {
        Sum,
        Min,
        Max,
        ArgMin,
        ArgMax,
    }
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
    /// Computes cumulative sums along one dimension.
    pub fn cumsum(&self, dim: usize) -> Result<Self> {
        if self.rank() != 0 {
            self.dim(dim)?;
        }
        Self::apply_one(OpId::Cumsum, &[self], &OpParams::Dim(dim as isize))
    }
}
