use super::internal_kernel;
use crate::tensor::Tensor;
use crate::tensor::ops::Eager;
use crate::{Error, Result};
use crate::{bind, primitives};

crate::tensor::ops::define_ops! { Ordering;
    74: Argsort => Tensor::argsort, Kernel, Fixed(1) -> Tensor [dim, descending] => order, Structured jvp(Zero) ir(Sort "rivet.argsort") lowering(Decomposition shared(all) => index_order);
    75: Sort => Tensor::sort, Kernel, Fixed(1) -> Tensor [dim, descending] => order, Structured jvp(Custom) jet(Linear) ir(Sort "rivet.sort") lowering(Decomposition shared(all) => index_order);
    76: SortWithIndices => Tensor::sort_with_indices, Kernel, Fixed(1) -> Pair [dim, descending] => order, Output jvp(Custom) jet(Linear) ir(Sort "rivet.sort_with_indices") lowering(Decomposition shared(all) => index_order);
    77: TopK => Tensor::topk, Kernel, Fixed(1) -> Tensor [k, dim, largest, sorted] => order, Structured jvp(Custom) jet(Linear) ir(TopK "rivet.topk") lowering(Decomposition shared(all) => index_order);
    78: TopKWithIndices => Tensor::topk_with_indices, Kernel, Fixed(1) -> Pair [k, dim, largest, sorted] => order, Output jvp(Custom) jet(Linear) ir(TopK "rivet.topk_with_indices") lowering(Decomposition shared(all) => index_order);
    79: ArgTopK => Tensor::argtopk, Kernel, Fixed(1) -> Tensor [k, dim, largest, sorted] => order, Structured jvp(Zero) ir(TopK "rivet.argtopk") lowering(Decomposition shared(all) => index_order);
    80: MinWithIndices => Tensor::min_with_indices, Kernel, Fixed(1) -> Pair [dim, keepdim] => reduce, Output jvp(Custom) jet(Linear) ir(DimKeep "rivet.min_with_indices") lowering(Decomposition, cpu => statistics);
    81: MaxWithIndices => Tensor::max_with_indices, Kernel, Fixed(1) -> Pair [dim, keepdim] => reduce, Output jvp(Custom) jet(Linear) ir(DimKeep "rivet.max_with_indices") lowering(Decomposition, cpu => statistics);
    82: Median => Tensor::median, Kernel, Fixed(1) -> Tensor [dim, keepdim] => reduce, Structured jvp(Custom) jet(Linear) ir(DimKeep "rivet.median") lowering(Decomposition shared(all) => index_order);
    83: MedianWithIndices => Tensor::median_with_indices, Kernel, Fixed(1) -> Pair [dim, keepdim] => reduce, Output jvp(Custom) jet(Linear) ir(DimKeep "rivet.median_with_indices") lowering(Decomposition shared(all) => index_order);
    84: Quantile => Tensor::quantile, Kernel, Fixed(1) -> Tensor [q, dim, keepdim] => reduce, Structured jvp(Custom) jet(Recurrence) ir(Quantile "rivet.quantile") lowering(Decomposition shared(all) => index_order);
    85: Percentile => Tensor::percentile, Kernel, Fixed(1) -> Tensor [p, dim, keepdim] => reduce, Structured jvp(Custom) jet(Recurrence) ir(Percentile "rivet.percentile") lowering(Decomposition shared(all) => index_order);
    86: NanMin => Tensor::nan_min, Kernel, Fixed(1) -> Tensor [dim, keepdim] => reduce, Structured jvp(Custom) jet(Linear) ir(DimKeep "rivet.nan_min") lowering(Decomposition, cpu);
    87: NanMax => Tensor::nan_max, Kernel, Fixed(1) -> Tensor [dim, keepdim] => reduce, Structured jvp(Custom) jet(Linear) ir(DimKeep "rivet.nan_max") lowering(Decomposition, cpu);
    88: NanSum => Tensor::nan_sum, Kernel, Fixed(1) -> Tensor [dim, keepdim] => reduce, Structured jvp(Custom) jet(Linear) ir(DimKeep "rivet.nan_sum") lowering(Decomposition, cpu);
    89: NanMean => Tensor::nan_mean, Kernel, Fixed(1) -> Tensor [dim, keepdim] => reduce, Structured jvp(Custom) jet(Linear) ir(DimKeep "rivet.nan_mean") lowering(Decomposition shared(all));
    311: ArgsortLastDim => Tensor::argsort_last_dim, Kernel, Fixed(1) -> Tensor [descending] => order, Structured jvp(Zero) ir(Descending "rivet.argsort_last_dim") lowering(Decomposition shared(all) => index_order);
}

#[derive(Clone, Copy)]
pub(crate) enum Outputs {
    Values,
    Indices,
    Both,
}

#[derive(Clone, Copy)]
pub(crate) enum Order {
    Select {
        k: usize,
        descending: bool,
        sorted: bool,
    },
    Extreme {
        min: bool,
    },
    Median,
    Quantile(f64),
    NanExtreme {
        min: bool,
    },
    NanSum,
    NanMean,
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

    fn select_ranked(
        &self,
        k: usize,
        dim: usize,
        largest: bool,
        sorted: bool,
        outputs: Outputs,
    ) -> Result<(Self, Option<Self>)> {
        let size = self.dim(dim)?;
        if k > size {
            return Err(Error::InvalidTopK { k, size });
        }
        let mut shape = self.dims().to_vec();
        shape[dim] = k;
        internal_kernel::order(
            self,
            dim,
            Order::Select {
                k,
                descending: largest,
                sorted,
            },
            outputs,
            shape.into(),
        )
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

    fn order_reduce(
        &self,
        dim: usize,
        keepdim: bool,
        op: Order,
        outputs: Outputs,
    ) -> Result<(Self, Option<Self>)> {
        let width = self.dim(dim)?;
        let mut dims = self.dims().to_vec();
        if keepdim {
            dims[dim] = 1;
        } else {
            dims.remove(dim);
        }
        if width == 0 {
            let op = match op {
                Order::Extreme { min: true } => "min_with_indices",
                Order::Extreme { min: false } => "max_with_indices",
                Order::Median => "median",
                Order::Quantile(_) => "quantile",
                Order::NanExtreme { min: true } => "nan_min",
                Order::NanExtreme { min: false } => "nan_max",
                Order::NanSum | Order::NanMean => {
                    return internal_kernel::order(self, dim, op, outputs, dims.into());
                }
                Order::Select { .. } => unreachable!("selection is not a reduction"),
            };
            return Err(Error::EmptyReduction { op, dim });
        }
        internal_kernel::order(self, dim, op, outputs, dims.into())
    }

    fn order_pair(&self, dim: usize, keepdim: bool, op: Order) -> Result<(Self, Self)> {
        let (values, indices) = self.order_reduce(dim, keepdim, op, Outputs::Both)?;
        Ok((values, indices.expect("joint reduction requested indices")))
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

    fn eager(self, [this]: [&Tensor; 1], (dim, descending): (usize, bool)) -> Result<Self::Output> {
        let width = this.dim(dim)?;
        if dim + 1 == this.rank() {
            return this.argsort_last_dim(descending);
        }
        this.argtopk(width, dim, descending, true)
    }
}

impl Eager<[&Tensor; 1], (usize, bool)> for primitives::Sort {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (dim, descending): (usize, bool)) -> Result<Self::Output> {
        this.topk(this.dim(dim)?, dim, descending, true)
    }
}

impl Eager<[&Tensor; 1], (usize, bool)> for primitives::SortWithIndices {
    type Output = (Tensor, Tensor);

    fn eager(self, [this]: [&Tensor; 1], (dim, descending): (usize, bool)) -> Result<Self::Output> {
        this.topk_with_indices(this.dim(dim)?, dim, descending, true)
    }
}

impl Eager<[&Tensor; 1], (usize, usize, bool, bool)> for primitives::TopK {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (k, dim, largest, sorted): (usize, usize, bool, bool),
    ) -> Result<Self::Output> {
        this.select_ranked(k, dim, largest, sorted, Outputs::Values)
            .map(|v| v.0)
    }
}

impl Eager<[&Tensor; 1], (usize, usize, bool, bool)> for primitives::TopKWithIndices {
    type Output = (Tensor, Tensor);

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (k, dim, largest, sorted): (usize, usize, bool, bool),
    ) -> Result<Self::Output> {
        let (values, indices) = this.select_ranked(k, dim, largest, sorted, Outputs::Both)?;
        Ok((values, indices.expect("joint topk requested indices")))
    }
}

impl Eager<[&Tensor; 1], (usize, usize, bool, bool)> for primitives::ArgTopK {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (k, dim, largest, sorted): (usize, usize, bool, bool),
    ) -> Result<Self::Output> {
        this.select_ranked(k, dim, largest, sorted, Outputs::Indices)
            .map(|v| v.0)
    }
}

impl Eager<[&Tensor; 1], (usize, bool)> for primitives::MinWithIndices {
    type Output = (Tensor, Tensor);

    fn eager(self, [this]: [&Tensor; 1], (dim, keepdim): (usize, bool)) -> Result<Self::Output> {
        this.order_pair(dim, keepdim, Order::Extreme { min: true })
    }
}

impl Eager<[&Tensor; 1], (usize, bool)> for primitives::MaxWithIndices {
    type Output = (Tensor, Tensor);

    fn eager(self, [this]: [&Tensor; 1], (dim, keepdim): (usize, bool)) -> Result<Self::Output> {
        this.order_pair(dim, keepdim, Order::Extreme { min: false })
    }
}

impl Eager<[&Tensor; 1], (usize, bool)> for primitives::Median {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (dim, keepdim): (usize, bool)) -> Result<Self::Output> {
        this.order_reduce(dim, keepdim, Order::Median, Outputs::Values)
            .map(|v| v.0)
    }
}

impl Eager<[&Tensor; 1], (usize, bool)> for primitives::MedianWithIndices {
    type Output = (Tensor, Tensor);

    fn eager(self, [this]: [&Tensor; 1], (dim, keepdim): (usize, bool)) -> Result<Self::Output> {
        this.order_pair(dim, keepdim, Order::Median)
    }
}

impl Eager<[&Tensor; 1], (f64, usize, bool)> for primitives::Quantile {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (q, dim, keepdim): (f64, usize, bool),
    ) -> Result<Self::Output> {
        if !(0.0..=1.0).contains(&q) {
            return Err(Error::InvalidQuantile {
                op: "quantile",
                upper: 1,
                value: q,
            });
        }
        this.order_reduce(dim, keepdim, Order::Quantile(q), Outputs::Values)
            .map(|v| v.0)
    }
}

impl Eager<[&Tensor; 1], (f64, usize, bool)> for primitives::Percentile {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (p, dim, keepdim): (f64, usize, bool),
    ) -> Result<Self::Output> {
        if !(0.0..=100.0).contains(&p) {
            return Err(Error::InvalidQuantile {
                op: "percentile",
                upper: 100,
                value: p,
            });
        }
        this.quantile(p / 100.0, dim, keepdim)
    }
}

impl Eager<[&Tensor; 1], (usize, bool)> for primitives::NanMin {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (dim, keepdim): (usize, bool)) -> Result<Self::Output> {
        this.order_reduce(
            dim,
            keepdim,
            Order::NanExtreme { min: true },
            Outputs::Values,
        )
        .map(|v| v.0)
    }
}

impl Eager<[&Tensor; 1], (usize, bool)> for primitives::NanMax {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (dim, keepdim): (usize, bool)) -> Result<Self::Output> {
        this.order_reduce(
            dim,
            keepdim,
            Order::NanExtreme { min: false },
            Outputs::Values,
        )
        .map(|v| v.0)
    }
}

impl Eager<[&Tensor; 1], (usize, bool)> for primitives::NanSum {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (dim, keepdim): (usize, bool)) -> Result<Self::Output> {
        if this.dtype().is_int() {
            return if keepdim {
                this.sum_keepdim(dim)
            } else {
                this.sum(dim)
            };
        }
        this.order_reduce(dim, keepdim, Order::NanSum, Outputs::Values)
            .map(|v| v.0)
    }
}

impl Eager<[&Tensor; 1], (usize, bool)> for primitives::NanMean {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (dim, keepdim): (usize, bool)) -> Result<Self::Output> {
        if this.dtype().is_int() {
            return if keepdim {
                this.mean_keepdim(dim)
            } else {
                this.mean(dim)
            };
        }
        this.order_reduce(dim, keepdim, Order::NanMean, Outputs::Values)
            .map(|v| v.0)
    }
}

impl Eager<[&Tensor; 1], bool> for primitives::ArgsortLastDim {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], descending: bool) -> Result<Self::Output> {
        if this.rank() == 0 {
            return Err(Error::InvalidDim { dim: 0, rank: 0 });
        }
        internal_kernel::argsort_last_dim(this, descending)
    }
}
