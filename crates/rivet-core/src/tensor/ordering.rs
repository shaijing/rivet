use super::Tensor;
#[cfg(feature = "autograd")]
use crate::autograd::{IndexRule, OrderingRule, VjpRule, is_grad_enabled};
use crate::cpu_backend::ordering::{Order, Outputs};
use crate::{Error, Result, Shape, Storage};

impl Tensor {
    fn ordered(
        &self,
        dim: usize,
        op: Order,
        outputs: Outputs,
        shape: Shape,
    ) -> Result<(Self, Option<Self>)> {
        let count = shape.checked_elem_count()?;
        #[cfg(feature = "autograd")]
        let track =
            self.requires_grad() && is_grad_enabled() && !matches!(outputs, Outputs::Indices);
        #[cfg(feature = "autograd")]
        let masked = matches!(
            op,
            Order::NanExtreme { .. } | Order::NanSum | Order::NanMean
        );
        #[cfg(feature = "autograd")]
        let outputs = if track && !masked {
            Outputs::Both
        } else {
            outputs
        };
        let (primary, indices) = {
            let data = self.storage().cpu()?;
            data.order(self.layout(), dim, op, outputs, count)?
        };
        let primary = Self::from_exact_owned_storage(Storage::Cpu(primary), shape)?;
        #[cfg(feature = "autograd")]
        if track && masked {
            // Keep the native primal (including NaN for an empty mean).
            // The derivative is a fixed masked reduction. Exact equality
            // selects both signs of zero and matching infinities, never NaN.
            let selected = if matches!(op, Order::NanExtreme { .. }) {
                let kept = if primary.rank() == self.rank() {
                    primary.clone()
                } else {
                    primary.unsqueeze(dim)?
                };
                self.is_close(&kept, 0., 0., false)?
            } else {
                self.classify(|v| !v.is_nan())?
            };
            let average = !matches!(op, Order::NanSum);
            let value = primary.record_masked(self, &selected, &[dim], average)?;
            return Ok((value, None));
        }
        #[cfg(feature = "autograd")]
        if track && let Order::Quantile(q) = op {
            let mut dims = primary.dims().to_vec();
            dims.push(2);
            let ranks = Self::from_exact_owned_storage(
                Storage::Cpu(indices.expect("tracked quantile requested ranks")),
                dims.into(),
            )?;
            let value = primary.record([self], || {
                Ok(VjpRule::Ordering(OrderingRule::quantile(
                    self, &ranks, dim, q,
                )?))
            })?;
            return Ok((value, None));
        }
        let indices = indices
            .map(|i| Self::from_exact_owned_storage(Storage::Cpu(i), primary.shape().clone()))
            .transpose()?;
        #[cfg(feature = "autograd")]
        if track {
            // A value-selecting reduction is a gather of width one followed
            // by an optional squeeze. Its index output is always discrete.
            let squeeze = primary.rank() < self.rank();
            let value = if squeeze {
                primary.unsqueeze(dim)?
            } else {
                primary
            };
            let value = value.record_index(self, || {
                let ids = indices
                    .as_ref()
                    .expect("tracked values requested positions");
                let expanded;
                let ids = if squeeze {
                    expanded = ids.unsqueeze(dim)?;
                    &expanded
                } else {
                    ids
                };
                Ok(IndexRule::Gather {
                    input: self.shape().clone(),
                    indexes: ids.save_value("ordering")?,
                    dim,
                })
            })?;
            let value = if squeeze { value.squeeze(dim)? } else { value };
            return Ok((value, indices));
        }
        Ok((primary, indices))
    }

    /// Stable I64 sort indices along one dimension. NaNs always come last.
    pub fn argsort(&self, dim: usize, descending: bool) -> Result<Self> {
        let width = self.dim(dim)?;
        if dim + 1 == self.rank() {
            return self.argsort_last_dim(descending);
        }
        self.argtopk(width, dim, descending, true)
    }

    /// Stable sorted values along one dimension.
    pub fn sort(&self, dim: usize, descending: bool) -> Result<Self> {
        self.topk(self.dim(dim)?, dim, descending, true)
    }

    /// Stable sorted values and their original I64 positions.
    pub fn sort_with_indices(&self, dim: usize, descending: bool) -> Result<(Self, Self)> {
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
        self.ordered(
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
        let (values, indices) = self.select_ranked(k, dim, largest, sorted, Outputs::Both)?;
        Ok((values, indices.expect("joint topk requested indices")))
    }

    /// Return only the original I64 positions selected by [`Self::topk`].
    pub fn argtopk(&self, k: usize, dim: usize, largest: bool, sorted: bool) -> Result<Self> {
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
                    return self.ordered(dim, op, outputs, dims.into());
                }
                Order::Select { .. } => unreachable!("selection is not a reduction"),
            };
            return Err(Error::EmptyReduction { op, dim });
        }
        self.ordered(dim, op, outputs, dims.into())
    }

    fn order_pair(&self, dim: usize, keepdim: bool, op: Order) -> Result<(Self, Self)> {
        let (values, indices) = self.order_reduce(dim, keepdim, op, Outputs::Both)?;
        Ok((values, indices.expect("joint reduction requested indices")))
    }

    /// Return the minimum and first I64 index, propagating the first NaN.
    pub fn min_with_indices(&self, dim: usize, keepdim: bool) -> Result<(Self, Self)> {
        self.order_pair(dim, keepdim, Order::Extreme { min: true })
    }

    /// Return the maximum and first I64 index, propagating the first NaN.
    pub fn max_with_indices(&self, dim: usize, keepdim: bool) -> Result<(Self, Self)> {
        self.order_pair(dim, keepdim, Order::Extreme { min: false })
    }

    /// Lower middle value in stable ascending order. The first NaN propagates.
    pub fn median(&self, dim: usize, keepdim: bool) -> Result<Self> {
        self.order_reduce(dim, keepdim, Order::Median, Outputs::Values)
            .map(|v| v.0)
    }

    /// Lower median and its original I64 position.
    pub fn median_with_indices(&self, dim: usize, keepdim: bool) -> Result<(Self, Self)> {
        self.order_pair(dim, keepdim, Order::Median)
    }

    /// Linearly interpolate at rank q * (n - 1) in F64. Any NaN propagates.
    pub fn quantile(&self, q: f64, dim: usize, keepdim: bool) -> Result<Self> {
        let q = probability(q, "quantile", 1)?;
        self.order_reduce(dim, keepdim, Order::Quantile(q), Outputs::Values)
            .map(|v| v.0)
    }

    /// Linearly interpolated F64 percentile for p in [0, 100].
    pub fn percentile(&self, p: f64, dim: usize, keepdim: bool) -> Result<Self> {
        let q = probability(p, "percentile", 100)?;
        self.order_reduce(dim, keepdim, Order::Quantile(q), Outputs::Values)
            .map(|v| v.0)
    }

    // Combine selected axes into a single trailing lane. Unselected axes
    // stay in input order. Each empty axis list selects one value per lane.
    fn order_dims(
        &self,
        dims: &[isize],
        keepdim: bool,
        op: Order,
        outputs: Outputs,
    ) -> Result<(Self, Option<Self>)> {
        if let [dim] = dims {
            return self.order_reduce(self.normalize_axis(*dim)?, keepdim, op, outputs);
        }
        let axes = self.normalize_axes(dims)?;
        let dim = self.rank() - axes.len();
        let lanes = if axes.is_empty() {
            self.unsqueeze(dim)?
        } else {
            let mut perm = (0..self.rank())
                .filter(|i| !axes.contains(i))
                .collect::<Vec<_>>();
            perm.extend_from_slice(&axes);
            if perm.is_sorted() {
                self.flatten_from(dim)?
            } else {
                self.permute(&perm)?.flatten_from(dim)?
            }
        };
        let (values, indices) = lanes.order_reduce(dim, false, op, outputs)?;
        if !keepdim || axes.is_empty() {
            return Ok((values, indices));
        }
        let mut shape = self.dims().to_vec();
        for axis in axes {
            shape[axis] = 1;
        }
        let indices = indices.map(|i| i.view(shape.as_slice())).transpose()?;
        Ok((values.view(shape)?, indices))
    }

    /// Lower median over signed axes, flattened in the order given.
    pub fn median_dims(&self, dims: &[isize], keepdim: bool) -> Result<Self> {
        self.order_dims(dims, keepdim, Order::Median, Outputs::Values)
            .map(|r| r.0)
    }

    /// Lower median and position in each flattened lane. The last axis in
    /// `dims` varies fastest, including when resolving ties.
    pub fn median_with_indices_dims(&self, dims: &[isize], keepdim: bool) -> Result<(Self, Self)> {
        let (values, indices) = self.order_dims(dims, keepdim, Order::Median, Outputs::Both)?;
        Ok((values, indices.expect("joint median requested indices")))
    }

    /// Linearly interpolated F64 quantile over signed axes in the order given.
    pub fn quantile_dims(&self, q: f64, dims: &[isize], keepdim: bool) -> Result<Self> {
        let q = probability(q, "quantile", 1)?;
        self.order_dims(dims, keepdim, Order::Quantile(q), Outputs::Values)
            .map(|r| r.0)
    }

    /// Linearly interpolated F64 percentile over signed axes in the order given.
    pub fn percentile_dims(&self, p: f64, dims: &[isize], keepdim: bool) -> Result<Self> {
        let q = probability(p, "percentile", 100)?;
        self.order_dims(dims, keepdim, Order::Quantile(q), Outputs::Values)
            .map(|r| r.0)
    }

    /// Minimum ignoring NaNs. An all-NaN lane returns NaN. Empty lanes are invalid.
    /// Ties split the derivative equally. All-NaN lanes have zero derivative.
    pub fn nan_min(&self, dim: usize, keepdim: bool) -> Result<Self> {
        self.order_reduce(
            dim,
            keepdim,
            Order::NanExtreme { min: true },
            Outputs::Values,
        )
        .map(|v| v.0)
    }

    /// Maximum ignoring NaNs. An all-NaN lane returns NaN. Empty lanes are invalid.
    /// Ties split the derivative equally. All-NaN lanes have zero derivative.
    pub fn nan_max(&self, dim: usize, keepdim: bool) -> Result<Self> {
        self.order_reduce(
            dim,
            keepdim,
            Order::NanExtreme { min: false },
            Outputs::Values,
        )
        .map(|v| v.0)
    }

    /// Sum ignoring NaNs. Empty and all-NaN lanes contribute zero.
    /// NaN input positions have zero derivative.
    pub fn nan_sum(&self, dim: usize, keepdim: bool) -> Result<Self> {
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
    /// Empty and all-NaN lanes have zero derivative.
    /// Integer inputs retain the normal mean semantics.
    pub fn nan_mean(&self, dim: usize, keepdim: bool) -> Result<Self> {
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

fn probability(value: f64, op: &'static str, upper: u8) -> Result<f64> {
    if !(0.0..=upper as f64).contains(&value) {
        return Err(Error::InvalidQuantile { op, upper, value });
    }
    Ok(value / upper as f64)
}
