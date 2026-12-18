//! Multi-axis reductions, joint statistics and scans.
use crate::Result;
use crate::tensor::Tensor;
use crate::tensor::ops::Eager;
use crate::{bind, primitives};

crate::tensor::ops::define_ops! { Reductions;
    /// Computes a numerically stable log-sum-exp over the listed dimensions.
    /// Dimensions are reduced in descending order and the result removes them.
    1: LogSumExp => Tensor::log_sum_exp, Kernel, Fixed(1) -> Tensor [dims] => reduce, Typed(Reduction), auto jvp(Custom) jet(Recurrence) ir(Dims "rivet.log_sum_exp");
    28: Sum => Tensor::sum, Kernel, Fixed(1) -> Tensor [dim] => reduce, Typed(Reduction), auto jvp(Linear) ir(Axis "rivet.sum");
    62: Mean => Tensor::mean, Kernel, Fixed(1) -> Tensor [dim] => reduce, Typed(Reduction), auto jvp(Linear) ir(Axis "rivet.mean");
    63: Min => Tensor::min, Kernel, Fixed(1) -> Tensor [dim] => reduce, Typed(Reduction), auto jvp(Custom) jet(Linear) ir(Axis "rivet.min");
    64: Max => Tensor::max, Kernel, Fixed(1) -> Tensor [dim] => reduce, Typed(Reduction), auto jvp(Custom) jet(Linear) ir(Axis "rivet.max");
    65: Var => Tensor::var, Kernel, Fixed(1) -> Tensor [dim] => reduce, Typed(Reduction), auto jvp(Custom) jet(Recurrence) ir(Axis "rivet.var");
    /// Sample standard deviation (correction = 1).
    66: Std => Tensor::std, Kernel, Fixed(1) -> Tensor [dim] => reduce, Typed(Reduction), auto jvp(Custom) jet(Recurrence) ir(Axis "rivet.std");
    /// Return (sample variance, mean) using one pass over each group.
    67: VarMean => Tensor::var_mean, Kernel, Fixed(1) -> Pair [dim] => reduce, Typed(Reduction), auto jvp(Custom) jet(Recurrence) ir(Axis "rivet.var_mean");
    /// Return (sample standard deviation, mean) using one pass over each group.
    68: StdMean => Tensor::std_mean, Kernel, Fixed(1) -> Pair [dim] => reduce, Typed(Reduction), auto jvp(Custom) jet(Recurrence) ir(Axis "rivet.std_mean");
    /// Product in the input dtype. Integer arithmetic wraps. Empty products equal one.
    69: Prod => Tensor::prod, Kernel, Fixed(1) -> Tensor [dim] => reduce, Typed(Reduction), auto jvp(Custom) jet(Recurrence) ir(Axis "rivet.prod");
    70: Cumsum => Tensor::cumsum, Kernel, Fixed(1) -> Tensor [dim] => order, Typed(Axis) jvp(Linear) ir(Axis "rivet.cumsum");
    /// Cumulative product along a single axis in the input dtype.
    71: Cumprod => Tensor::cumprod, Kernel, Fixed(1) -> Tensor [dim] => order, Typed(Axis), auto jvp(Custom) jet(Recurrence) ir(Axis "rivet.cumprod");
    /// Return prefix minima and first matching I64 indices. The first NaN wins.
    72: Cummin => Tensor::cummin, Kernel, Fixed(1) -> Pair [dim] => order, Typed(Axis), auto jvp(Custom) jet(Linear) ir(Axis "rivet.cummin");
    /// Return prefix maxima and first matching I64 indices. The first NaN wins.
    73: Cummax => Tensor::cummax, Kernel, Fixed(1) -> Pair [dim] => order, Typed(Axis), auto jvp(Custom) jet(Linear) ir(Axis "rivet.cummax");
    223: ArgMin => Tensor::argmin, Kernel, Fixed(1) -> Tensor [dim] => reduce, Typed(Reduction), auto jvp(Zero) ir(Axis "rivet.argmin");
    224: ArgMax => Tensor::argmax, Kernel, Fixed(1) -> Tensor [dim] => reduce, Typed(Reduction), auto jvp(Zero) ir(Axis "rivet.argmax");
    249: SumAll => Tensor::sum_all, Kernel, Fixed(1) -> Tensor [] => reduce, Typed(Reduction), auto jvp(Linear) ir(Plain "rivet.sum_all");
    250: SumKeepdim => Tensor::sum_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, Typed(Reduction), auto jvp(Linear) ir(Axis "rivet.sum_keepdim");
    251: MinAll => Tensor::min_all, Kernel, Fixed(1) -> Tensor [] => reduce, Typed(Reduction), auto jvp(Custom) jet(Linear) ir(Plain "rivet.min_all");
    252: MinKeepdim => Tensor::min_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, Typed(Reduction), auto jvp(Custom) jet(Linear) ir(Axis "rivet.min_keepdim");
    253: MaxAll => Tensor::max_all, Kernel, Fixed(1) -> Tensor [] => reduce, Typed(Reduction), auto jvp(Custom) jet(Linear) ir(Plain "rivet.max_all");
    254: MaxKeepdim => Tensor::max_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, Typed(Reduction), auto jvp(Custom) jet(Linear) ir(Axis "rivet.max_keepdim");
    255: MeanAll => Tensor::mean_all, Kernel, Fixed(1) -> Tensor [] => reduce, Typed(Reduction), auto jvp(Linear) ir(Plain "rivet.mean_all");
    256: MeanKeepdim => Tensor::mean_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, Typed(Reduction), auto jvp(Linear) ir(Axis "rivet.mean_keepdim");
    /// Reduce over signed axes. An empty list preserves the input.
    360: SumDims => Tensor::sum_dims, Kernel, Fixed(1) -> Tensor [dims, keepdim] => reduce, Typed(Reduction), auto jvp(Linear) ir(Reduce "rivet.sum_dims");
    /// Reduce over signed axes. An empty list preserves the input.
    361: MinDims => Tensor::min_dims, Kernel, Fixed(1) -> Tensor [dims, keepdim] => reduce, Typed(Reduction), auto jvp(Custom) jet(Linear) ir(Reduce "rivet.min_dims");
    /// Reduce over signed axes. An empty list preserves the input.
    362: MaxDims => Tensor::max_dims, Kernel, Fixed(1) -> Tensor [dims, keepdim] => reduce, Typed(Reduction), auto jvp(Custom) jet(Linear) ir(Reduce "rivet.max_dims");
    /// Compute a mean over the complete group, rounding only once.
    257: MeanDims => Tensor::mean_dims, Kernel, Fixed(1) -> Tensor [dims, keepdim] => reduce, Typed(Reduction), auto jvp(Linear) ir(Reduce "rivet.mean_dims");
    258: ArgMinKeepdim => Tensor::argmin_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, Typed(Reduction), auto jvp(Zero) ir(Axis "rivet.argmin_keepdim");
    259: ArgMaxKeepdim => Tensor::argmax_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, Typed(Reduction), auto jvp(Zero) ir(Axis "rivet.argmax_keepdim");
    260: ProdAll => Tensor::prod_all, Kernel, Fixed(1) -> Tensor [] => reduce, Typed(Reduction), auto jvp(Custom) jet(Recurrence) ir(Plain "rivet.prod_all");
    261: ProdDims => Tensor::prod_dims, Kernel, Fixed(1) -> Tensor [dims, keepdim] => reduce, Typed(Reduction), auto jvp(Custom) jet(Recurrence) ir(Reduce "rivet.prod_dims");
    262: ProdKeepdim => Tensor::prod_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, Typed(Reduction), auto jvp(Custom) jet(Recurrence) ir(Axis "rivet.prod_keepdim");
    263: StdDims => Tensor::std_dims, Kernel, Fixed(1) -> Tensor [dims, keepdim, correction] => reduce, Typed(Reduction), auto jvp(Custom) jet(Recurrence) ir(Stats "rivet.std_dims");
    264: StdKeepdim => Tensor::std_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, Typed(Reduction), auto jvp(Custom) jet(Recurrence) ir(Axis "rivet.std_keepdim");
    265: StdMeanDims => Tensor::std_mean_dims, Kernel, Fixed(1) -> Pair [dims, keepdim, correction] => reduce, Typed(Reduction), auto jvp(Custom) jet(Recurrence) ir(Stats "rivet.std_mean_dims");
    266: StdWithCorrection => Tensor::std_with_correction, Kernel, Fixed(1) -> Tensor [dim, correction] => reduce, Typed(Reduction), auto jvp(Custom) jet(Recurrence) ir(Correction "rivet.std_with_correction");
    267: VarDims => Tensor::var_dims, Kernel, Fixed(1) -> Tensor [dims, keepdim, correction] => reduce, Typed(Reduction), auto jvp(Custom) jet(Recurrence) ir(Stats "rivet.var_dims");
    268: VarKeepdim => Tensor::var_keepdim, Kernel, Fixed(1) -> Tensor [dim] => reduce, Typed(Reduction), auto jvp(Custom) jet(Recurrence) ir(Axis "rivet.var_keepdim");
    269: VarMeanDims => Tensor::var_mean_dims, Kernel, Fixed(1) -> Pair [dims, keepdim, correction] => reduce, Typed(Reduction), auto jvp(Custom) jet(Recurrence) ir(Stats "rivet.var_mean_dims");
    /// Variance with denominator `group_size - correction`.
    270: VarWithCorrection => Tensor::var_with_correction, Kernel, Fixed(1) -> Tensor [dim, correction] => reduce, Typed(Reduction), auto jvp(Custom) jet(Recurrence) ir(Correction "rivet.var_with_correction");
    /// Signed axes for log-sum-exp. Repeated axes are coalesced.
    319: LogSumExpDims => Tensor::log_sum_exp_dims, Kernel, Fixed(1) -> Tensor [dims, keepdim] => reduce, Typed(Reduction), auto jvp(Custom) jet(Recurrence) ir(Reduce "rivet.log_sum_exp_dims");
    /// Like [`Tensor::log_sum_exp`] but retain the reduced axes at length one.
    320: LogSumExpKeepdim => Tensor::log_sum_exp_keepdim, Kernel, Fixed(1) -> Tensor [dims] => reduce, Typed(Reduction), auto jvp(Custom) jet(Recurrence) ir(Dims "rivet.log_sum_exp_keepdim");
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
        bind(primitives::Cumsum, [self], dim)
    }
}

impl Eager<[&Tensor; 1], usize> for primitives::Cumsum {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], dim: usize) -> Result<Self::Output> {
        if this.rank() != 0 {
            this.dim(dim)?;
        }
        crate::tensor::ops::typed::execute::<markers::Cumsum>([this], dim as isize)
    }
}
