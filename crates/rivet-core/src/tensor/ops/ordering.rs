use crate::Result;
use crate::tensor::Tensor;
use crate::tensor::ops::Eager;
use crate::{bind, primitives};

crate::tensor::ops::define_ops! { Ordering;
    74: Argsort => Tensor::argsort, Kernel, Fixed(1) -> Tensor [dim, descending] => order jvp(Zero) ir(Sort "rivet.argsort") lowering(Decomposition shared(all) => index_order);
    75: Sort => Tensor::sort, Kernel, Fixed(1) -> Tensor [dim, descending] => order jvp(Custom) jet(Linear) ir(Sort "rivet.sort") lowering(Decomposition shared(all) => index_order);
    76: SortWithIndices => Tensor::sort_with_indices, Kernel, Fixed(1) -> Pair [dim, descending] => order jvp(Custom) jet(Linear) ir(Sort "rivet.sort_with_indices") lowering(Decomposition shared(all) => index_order);
    77: TopK => Tensor::topk, Kernel, Fixed(1) -> Tensor [k, dim, largest, sorted] => order jvp(Custom) jet(Linear) ir(TopK "rivet.topk") lowering(Decomposition shared(all) => index_order);
    78: TopKWithIndices => Tensor::topk_with_indices, Kernel, Fixed(1) -> Pair [k, dim, largest, sorted] => order jvp(Custom) jet(Linear) ir(TopK "rivet.topk_with_indices") lowering(Decomposition shared(all) => index_order);
    79: ArgTopK => Tensor::argtopk, Kernel, Fixed(1) -> Tensor [k, dim, largest, sorted] => order jvp(Zero) ir(TopK "rivet.argtopk") lowering(Decomposition shared(all) => index_order);
    80: MinWithIndices => Tensor::min_with_indices, Kernel, Fixed(1) -> Pair [dim, keepdim] => reduce jvp(Custom) jet(Linear) batch(Reduction) ir(DimKeep "rivet.min_with_indices") lowering(Decomposition, cpu_all => statistics);
    81: MaxWithIndices => Tensor::max_with_indices, Kernel, Fixed(1) -> Pair [dim, keepdim] => reduce jvp(Custom) jet(Linear) batch(Reduction) ir(DimKeep "rivet.max_with_indices") lowering(Decomposition, cpu_all => statistics);
    82: Median => Tensor::median, Kernel, Fixed(1) -> Tensor [dim, keepdim] => reduce jvp(Custom) jet(Linear) batch(Reduction) ir(DimKeep "rivet.median") lowering(Decomposition shared(all) => index_order);
    83: MedianWithIndices => Tensor::median_with_indices, Kernel, Fixed(1) -> Pair [dim, keepdim] => reduce jvp(Custom) jet(Linear) batch(Reduction) ir(DimKeep "rivet.median_with_indices") lowering(Decomposition shared(all) => index_order);
    84: Quantile => Tensor::quantile, Kernel, Fixed(1) -> Tensor [q, dim, keepdim] => reduce jvp(Custom) jet(Recurrence) batch(Reduction) ir(Quantile "rivet.quantile") lowering(Decomposition shared(all) => index_order);
    85: Percentile => Tensor::percentile, Kernel, Fixed(1) -> Tensor [p, dim, keepdim] => reduce jvp(Custom) jet(Recurrence) batch(Reduction) ir(Percentile "rivet.percentile") lowering(Decomposition shared(all) => index_order);
    86: NanMin => Tensor::nan_min, Kernel, Fixed(1) -> Tensor [dim, keepdim] => reduce jvp(Custom) jet(Linear) batch(Reduction) ir(DimKeep "rivet.nan_min") lowering(Decomposition, cpu_all);
    87: NanMax => Tensor::nan_max, Kernel, Fixed(1) -> Tensor [dim, keepdim] => reduce jvp(Custom) jet(Linear) batch(Reduction) ir(DimKeep "rivet.nan_max") lowering(Decomposition, cpu_all);
    88: NanSum => Tensor::nan_sum, Kernel, Fixed(1) -> Tensor [dim, keepdim] => reduce jvp(Custom) jet(Linear) batch(Reduction) ir(DimKeep "rivet.nan_sum") lowering(Decomposition, cpu_all);
    89: NanMean => Tensor::nan_mean, Kernel, Fixed(1) -> Tensor [dim, keepdim] => reduce jvp(Custom) jet(Linear) batch(Reduction) ir(DimKeep "rivet.nan_mean") lowering(Decomposition shared(all));
    311: ArgsortLastDim => Tensor::argsort_last_dim, Kernel, Fixed(1) -> Tensor [descending] => order jvp(Zero) ir(Descending "rivet.argsort_last_dim") lowering(Decomposition shared(all) => index_order);
}

impl Tensor {
    /// Stable I64 sort indices along one dimension. NaNs always come last.
    pub fn argsort(&self, dim: usize, descending: bool) -> Result<Self> {
        bind(primitives::Argsort, [self], (dim, descending))
    }

    /// Stable sorted values along one dimension.
    pub fn sort(&self, dim: usize, descending: bool) -> Result<Self> {
        bind(primitives::Sort, [self], (dim, descending))
    }

    /// Stable sorted values and their original I64 positions.
    pub fn sort_with_indices(&self, dim: usize, descending: bool) -> Result<(Self, Self)> {
        bind(primitives::SortWithIndices, [self], (dim, descending))
    }

    /// Select k values. Ties favor earlier indices. When sorted is false,
    /// emit the chosen values in input order.
    pub fn topk(&self, k: usize, dim: usize, largest: bool, sorted: bool) -> Result<Self> {
        bind(primitives::TopK, [self], (k, dim, largest, sorted))
    }

    /// Return the selected values and I64 positions, in the same order.
    pub fn topk_with_indices(
        &self,
        k: usize,
        dim: usize,
        largest: bool,
        sorted: bool,
    ) -> Result<(Self, Self)> {
        bind(
            primitives::TopKWithIndices,
            [self],
            (k, dim, largest, sorted),
        )
    }

    /// Return only the original I64 positions selected by [`Self::topk`].
    pub fn argtopk(&self, k: usize, dim: usize, largest: bool, sorted: bool) -> Result<Self> {
        bind(primitives::ArgTopK, [self], (k, dim, largest, sorted))
    }

    /// Return the minimum and first I64 index, propagating the first NaN.
    pub fn min_with_indices(&self, dim: usize, keepdim: bool) -> Result<(Self, Self)> {
        bind(primitives::MinWithIndices, [self], (dim, keepdim))
    }

    /// Return the maximum and first I64 index, propagating the first NaN.
    pub fn max_with_indices(&self, dim: usize, keepdim: bool) -> Result<(Self, Self)> {
        bind(primitives::MaxWithIndices, [self], (dim, keepdim))
    }

    /// Lower middle value in stable ascending order. The first NaN propagates.
    pub fn median(&self, dim: usize, keepdim: bool) -> Result<Self> {
        bind(primitives::Median, [self], (dim, keepdim))
    }

    /// Lower median and its original I64 position.
    pub fn median_with_indices(&self, dim: usize, keepdim: bool) -> Result<(Self, Self)> {
        bind(primitives::MedianWithIndices, [self], (dim, keepdim))
    }

    /// Linearly interpolate at rank q * (n - 1) in F64. Any NaN propagates.
    pub fn quantile(&self, q: f64, dim: usize, keepdim: bool) -> Result<Self> {
        bind(primitives::Quantile, [self], (q, dim, keepdim))
    }

    /// Linearly interpolated F64 percentile for p in [0, 100].
    pub fn percentile(&self, p: f64, dim: usize, keepdim: bool) -> Result<Self> {
        bind(primitives::Percentile, [self], (p, dim, keepdim))
    }

    /// Minimum ignoring NaNs. An all-NaN lane returns NaN. Empty lanes are invalid.
    pub fn nan_min(&self, dim: usize, keepdim: bool) -> Result<Self> {
        bind(primitives::NanMin, [self], (dim, keepdim))
    }

    /// Maximum ignoring NaNs. An all-NaN lane returns NaN. Empty lanes are invalid.
    pub fn nan_max(&self, dim: usize, keepdim: bool) -> Result<Self> {
        bind(primitives::NanMax, [self], (dim, keepdim))
    }

    /// Sum ignoring NaNs. Empty and all-NaN lanes contribute zero.
    pub fn nan_sum(&self, dim: usize, keepdim: bool) -> Result<Self> {
        bind(primitives::NanSum, [self], (dim, keepdim))
    }

    /// Mean ignoring NaNs. No valid samples yields NaN for floating input.
    /// Integer inputs retain the normal mean semantics.
    pub fn nan_mean(&self, dim: usize, keepdim: bool) -> Result<Self> {
        bind(primitives::NanMean, [self], (dim, keepdim))
    }
}

impl Tensor {
    /// Returns I64 indices that sort each row along the last dimension.
    /// Equal elements keep their input order. NaNs sort last in either direction.
    pub fn argsort_last_dim(&self, descending: bool) -> Result<Self> {
        bind(primitives::ArgsortLastDim, [self], descending)
    }
}

impl Eager<[&Tensor; 1], (usize, bool)> for primitives::Argsort {
    type Output = Tensor;
}

impl Eager<[&Tensor; 1], (usize, bool)> for primitives::Sort {
    type Output = Tensor;
}

impl Eager<[&Tensor; 1], (usize, bool)> for primitives::SortWithIndices {
    type Output = (Tensor, Tensor);
}

impl Eager<[&Tensor; 1], (usize, usize, bool, bool)> for primitives::TopK {
    type Output = Tensor;
}

impl Eager<[&Tensor; 1], (usize, usize, bool, bool)> for primitives::TopKWithIndices {
    type Output = (Tensor, Tensor);
}

impl Eager<[&Tensor; 1], (usize, usize, bool, bool)> for primitives::ArgTopK {
    type Output = Tensor;
}

impl Eager<[&Tensor; 1], (usize, bool)> for primitives::MinWithIndices {
    type Output = (Tensor, Tensor);
}

impl Eager<[&Tensor; 1], (usize, bool)> for primitives::MaxWithIndices {
    type Output = (Tensor, Tensor);
}

impl Eager<[&Tensor; 1], (usize, bool)> for primitives::Median {
    type Output = Tensor;
}

impl Eager<[&Tensor; 1], (usize, bool)> for primitives::MedianWithIndices {
    type Output = (Tensor, Tensor);
}

impl Eager<[&Tensor; 1], (f64, usize, bool)> for primitives::Quantile {
    type Output = Tensor;
}

impl Eager<[&Tensor; 1], (f64, usize, bool)> for primitives::Percentile {
    type Output = Tensor;
}

impl Eager<[&Tensor; 1], (usize, bool)> for primitives::NanMin {
    type Output = Tensor;
}

impl Eager<[&Tensor; 1], (usize, bool)> for primitives::NanMax {
    type Output = Tensor;
}

impl Eager<[&Tensor; 1], (usize, bool)> for primitives::NanSum {
    type Output = Tensor;
}

impl Eager<[&Tensor; 1], (usize, bool)> for primitives::NanMean {
    type Output = Tensor;
}

impl Eager<[&Tensor; 1], bool> for primitives::ArgsortLastDim {
    type Output = Tensor;
}
