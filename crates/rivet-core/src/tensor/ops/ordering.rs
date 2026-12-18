use super::internal_kernel;
use crate::tensor::Tensor;
use crate::{Error, Result};

crate::tensor::ops::define_ops! { Ordering;
    74: Argsort => Tensor::argsort, Kernel, Fixed(1) -> Tensor [dim, descending] => order, Structured;
    75: Sort => Tensor::sort, Kernel, Fixed(1) -> Tensor [dim, descending] => order, Structured;
    76: SortWithIndices => Tensor::sort_with_indices, Kernel, Fixed(1) -> Pair [dim, descending] => order, Output;
    77: TopK => Tensor::topk, Kernel, Fixed(1) -> Tensor [k, dim, largest, sorted] => order, Structured;
    78: TopKWithIndices => Tensor::topk_with_indices, Kernel, Fixed(1) -> Pair [k, dim, largest, sorted] => order, Output;
    79: ArgTopK => Tensor::argtopk, Kernel, Fixed(1) -> Tensor [k, dim, largest, sorted] => order, Structured;
    80: MinWithIndices => Tensor::min_with_indices, Kernel, Fixed(1) -> Pair [dim, keepdim] => reduce, Output;
    81: MaxWithIndices => Tensor::max_with_indices, Kernel, Fixed(1) -> Pair [dim, keepdim] => reduce, Output;
    82: Median => Tensor::median, Kernel, Fixed(1) -> Tensor [dim, keepdim] => reduce, Structured;
    83: MedianWithIndices => Tensor::median_with_indices, Kernel, Fixed(1) -> Pair [dim, keepdim] => reduce, Output;
    84: Quantile => Tensor::quantile, Kernel, Fixed(1) -> Tensor [q, dim, keepdim] => reduce, Structured;
    85: Percentile => Tensor::percentile, Kernel, Fixed(1) -> Tensor [p, dim, keepdim] => reduce, Structured;
    86: NanMin => Tensor::nan_min, Kernel, Fixed(1) -> Tensor [dim, keepdim] => reduce, Structured;
    87: NanMax => Tensor::nan_max, Kernel, Fixed(1) -> Tensor [dim, keepdim] => reduce, Structured;
    88: NanSum => Tensor::nan_sum, Kernel, Fixed(1) -> Tensor [dim, keepdim] => reduce, Structured;
    89: NanMean => Tensor::nan_mean, Kernel, Fixed(1) -> Tensor [dim, keepdim] => reduce, Structured;
    311: ArgsortLastDim => Tensor::argsort_last_dim, Kernel, Fixed(1) -> Tensor [descending] => order, Structured;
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
        let _scope = defs::Argsort.enter();
        let width = self.dim(dim)?;
        if dim + 1 == self.rank() {
            return self.argsort_last_dim(descending);
        }
        self.argtopk(width, dim, descending, true)
    }

    /// Stable sorted values along one dimension.
    pub fn sort(&self, dim: usize, descending: bool) -> Result<Self> {
        let _scope = defs::Sort.enter();
        self.topk(self.dim(dim)?, dim, descending, true)
    }

    /// Stable sorted values and their original I64 positions.
    pub fn sort_with_indices(&self, dim: usize, descending: bool) -> Result<(Self, Self)> {
        let _scope = defs::SortWithIndices.enter();
        self.topk_with_indices(self.dim(dim)?, dim, descending, true)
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
        let _scope = defs::TopK.enter();
        self.select_ranked(k, dim, largest, sorted, Outputs::Values)
            .map(|v| v.0)
    }

    /// Return the selected values and I64 positions, in the same order.
    pub fn topk_with_indices(
        &self,
        k: usize,
        dim: usize,
        largest: bool,
        sorted: bool,
    ) -> Result<(Self, Self)> {
        let _scope = defs::TopKWithIndices.enter();
        let (values, indices) = self.select_ranked(k, dim, largest, sorted, Outputs::Both)?;
        Ok((values, indices.expect("joint topk requested indices")))
    }

    /// Return only the original I64 positions selected by [`Self::topk`].
    pub fn argtopk(&self, k: usize, dim: usize, largest: bool, sorted: bool) -> Result<Self> {
        let _scope = defs::ArgTopK.enter();
        self.select_ranked(k, dim, largest, sorted, Outputs::Indices)
            .map(|v| v.0)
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
        let _scope = defs::MinWithIndices.enter();
        self.order_pair(dim, keepdim, Order::Extreme { min: true })
    }

    /// Return the maximum and first I64 index, propagating the first NaN.
    pub fn max_with_indices(&self, dim: usize, keepdim: bool) -> Result<(Self, Self)> {
        let _scope = defs::MaxWithIndices.enter();
        self.order_pair(dim, keepdim, Order::Extreme { min: false })
    }

    /// Lower middle value in stable ascending order. The first NaN propagates.
    pub fn median(&self, dim: usize, keepdim: bool) -> Result<Self> {
        let _scope = defs::Median.enter();
        self.order_reduce(dim, keepdim, Order::Median, Outputs::Values)
            .map(|v| v.0)
    }

    /// Lower median and its original I64 position.
    pub fn median_with_indices(&self, dim: usize, keepdim: bool) -> Result<(Self, Self)> {
        let _scope = defs::MedianWithIndices.enter();
        self.order_pair(dim, keepdim, Order::Median)
    }

    /// Linearly interpolate at rank q * (n - 1) in F64. Any NaN propagates.
    pub fn quantile(&self, q: f64, dim: usize, keepdim: bool) -> Result<Self> {
        let _scope = defs::Quantile.enter();
        if !(0.0..=1.0).contains(&q) {
            return Err(Error::InvalidQuantile {
                op: "quantile",
                upper: 1,
                value: q,
            });
        }
        self.order_reduce(dim, keepdim, Order::Quantile(q), Outputs::Values)
            .map(|v| v.0)
    }

    /// Linearly interpolated F64 percentile for p in [0, 100].
    pub fn percentile(&self, p: f64, dim: usize, keepdim: bool) -> Result<Self> {
        let _scope = defs::Percentile.enter();
        if !(0.0..=100.0).contains(&p) {
            return Err(Error::InvalidQuantile {
                op: "percentile",
                upper: 100,
                value: p,
            });
        }
        self.quantile(p / 100.0, dim, keepdim)
    }

    /// Minimum ignoring NaNs. An all-NaN lane returns NaN. Empty lanes are invalid.
    pub fn nan_min(&self, dim: usize, keepdim: bool) -> Result<Self> {
        let _scope = defs::NanMin.enter();
        self.order_reduce(
            dim,
            keepdim,
            Order::NanExtreme { min: true },
            Outputs::Values,
        )
        .map(|v| v.0)
    }

    /// Maximum ignoring NaNs. An all-NaN lane returns NaN. Empty lanes are invalid.
    pub fn nan_max(&self, dim: usize, keepdim: bool) -> Result<Self> {
        let _scope = defs::NanMax.enter();
        self.order_reduce(
            dim,
            keepdim,
            Order::NanExtreme { min: false },
            Outputs::Values,
        )
        .map(|v| v.0)
    }

    /// Sum ignoring NaNs. Empty and all-NaN lanes contribute zero.
    pub fn nan_sum(&self, dim: usize, keepdim: bool) -> Result<Self> {
        let _scope = defs::NanSum.enter();
        if self.dtype().is_int() {
            return if keepdim {
                self.sum_keepdim(dim)
            } else {
                self.sum(dim)
            };
        }
        self.order_reduce(dim, keepdim, Order::NanSum, Outputs::Values)
            .map(|v| v.0)
    }

    /// Mean ignoring NaNs. No valid samples yields NaN for floating input.
    /// Integer inputs retain the normal mean semantics.
    pub fn nan_mean(&self, dim: usize, keepdim: bool) -> Result<Self> {
        let _scope = defs::NanMean.enter();
        if self.dtype().is_int() {
            return if keepdim {
                self.mean_keepdim(dim)
            } else {
                self.mean(dim)
            };
        }
        self.order_reduce(dim, keepdim, Order::NanMean, Outputs::Values)
            .map(|v| v.0)
    }
}

impl Tensor {
    /// Returns I64 indices that sort each row along the last dimension.
    /// Equal elements keep their input order. NaNs sort last in either direction.
    pub fn argsort_last_dim(&self, descending: bool) -> Result<Self> {
        let _scope = defs::ArgsortLastDim.enter();
        if self.rank() == 0 {
            return Err(Error::InvalidDim { dim: 0, rank: 0 });
        }
        internal_kernel::argsort_last_dim(self, descending)
    }
}
