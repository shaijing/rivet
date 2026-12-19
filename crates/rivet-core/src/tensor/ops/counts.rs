//! Dense counts have an explicit bin limit. Sparse category counts scale
//! with the number of distinct labels rather than the largest label.
use super::element::Number;
use crate::tensor::Tensor;
use crate::tensor::ops::Eager;
use crate::tensor::ops::internal_kernel::coordinate;
use crate::{DType, Error, Result};
use crate::{bind, primitives};
use std::{cmp::Ordering, collections::BTreeMap};

crate::tensor::ops::define_ops! { Counts;
    118: Histogram => Tensor::histogram, Kernel, Range(1, 2) -> Pair [bins, range] => special, Output jvp(Custom) jet(Recurrence) ir(Histogram "rivet.histogram") lowering(HostFfi);
    119: UniqueWithCounts => Tensor::unique_with_counts, Kernel, Fixed(1) -> Pair [] => special, Output jvp(Zero) ir(Plain "rivet.unique_with_counts") lowering(HostFfi);
    129: BinCount => Tensor::bincount, Kernel, Range(1, 2) -> Tensor [minlength, max_bins] => special, Structured jvp(Custom) jet(Recurrence) ir(BinCount "rivet.bincount") lowering(HostFfi);
}

#[derive(Clone, Copy)]
struct Key<T>(T);
impl<T: Number + PartialOrd> Ord for Key<T> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0
            .partial_cmp(&other.0)
            .unwrap_or_else(|| self.0.is_nan().cmp(&other.0.is_nan()))
    }
}
impl<T: Number + PartialOrd> PartialOrd for Key<T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl<T: Number + PartialOrd> PartialEq for Key<T> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl<T: Number + PartialOrd> Eq for Key<T> {}

fn frequencies<T: Number + PartialOrd + crate::TensorElement>(
    input: &Tensor,
) -> Result<BTreeMap<Key<T>, i64>> {
    input.with_storage(|storage, layout| {
        let data = storage.as_slice::<T>()?;
        let mut counts = BTreeMap::<Key<T>, i64>::new();
        let (split, len, step) = layout.strided_suffix(0);
        for base in layout.block_offsets(split) {
            // Collapse repeated values without looping over a huge virtual dimension.
            let visits = if step == 0 { 1 } else { len };
            let increment =
                i64::try_from(len / visits).map_err(|_| Error::ShapeElementCountOverflow)?;
            for i in 0..visits {
                let n = counts.entry(Key(data[base + i * step])).or_default();
                *n = n
                    .checked_add(increment)
                    .ok_or(Error::ShapeElementCountOverflow)?;
            }
        }
        Ok(counts)
    })
}

fn unique<T: Number + PartialOrd + crate::TensorElement>(
    input: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let counts = frequencies::<T>(input)?;
    Ok((
        Tensor::from_exact_iter(counts.keys().map(|key| key.0), counts.len(), input.device())?,
        Tensor::from_exact_iter(counts.values().copied(), counts.len(), input.device())?,
    ))
}

impl Tensor {
    pub(crate) fn unique_len(&self) -> Result<usize> {
        numeric_type!(self.dtype(), |T| Ok(frequencies::<T>(self)?.len()))
    }
}

fn invalid(op: &'static str, reason: &'static str) -> Error {
    Error::InvalidArgument { op, reason }
}

impl Tensor {
    /// Sorted distinct values and I64 frequencies over all logical elements.
    /// All NaNs are grouped in the final bin. Both signs of zero compare equal.
    pub fn unique_with_counts(&self) -> Result<(Self, Self)> {
        bind(primitives::UniqueWithCounts, [self], ())
    }

    /// Count a vector of nonnegative labels. Weights produce F64 output.
    /// Use unique_with_counts for sparse labels above the chosen memory budget.
    pub fn bincount(
        &self,
        minlength: usize,
        weights: Option<&Self>,
        max_bins: usize,
    ) -> Result<Self> {
        bind(primitives::BinCount, (self, weights), (minlength, max_bins))
    }

    /// Equal-width histogram and F64 bin edges. The final right edge is
    /// inclusive. Nonfinite data and out-of-range observations are ignored.
    pub fn histogram(
        &self,
        bins: usize,
        range: Option<(f64, f64)>,
        weights: Option<&Self>,
    ) -> Result<(Self, Self)> {
        bind(primitives::Histogram, (self, weights), (bins, range))
    }

    fn count_bins(
        &self,
        bins: usize,
        weights: Option<&Self>,
        index: impl Fn(usize) -> Result<Option<usize>>,
    ) -> Result<Self> {
        if let Some(w) = weights {
            if !self.device().same_device(w.device()) {
                return Err(Error::DeviceMismatch);
            }
            if self.shape() != w.shape() {
                return Err(Error::ShapeMismatchBinary {
                    lhs: self.dims().to_vec(),
                    rhs: w.dims().to_vec(),
                });
            }
        }
        let dtype = if weights.is_some() {
            DType::F64
        } else {
            DType::I64
        };
        let mut output = Self::zeros(bins, dtype, self.device())?
            .try_into_exclusive()
            .map_err(|_| Error::StorageAliasConflict { op: "count_bins" })?;
        let (storage, _) = output.storage_and_layout_mut();
        if let Some(weights) = weights {
            let dst = storage.as_mut_slice::<f64>()?;
            weights.to_dtype(DType::F64)?.with_storage(|w, layout| {
                let vals = w.as_slice::<f64>()?;
                for (i, j) in self.strided_index()?.zip(layout.strided_index()) {
                    if let Some(bin) = index(i)? {
                        dst[bin] += vals[j];
                    }
                }
                Ok(())
            })?;
        } else {
            let dst = storage.as_mut_slice::<i64>()?;
            let (split, len, step) = self.layout()?.strided_suffix(0);
            for base in self.layout()?.block_offsets(split) {
                let visits = if step == 0 { 1 } else { len };
                let increment =
                    i64::try_from(len / visits).map_err(|_| Error::ShapeElementCountOverflow)?;
                for i in 0..visits {
                    if let Some(bin) = index(base + i * step)? {
                        dst[bin] = dst[bin]
                            .checked_add(increment)
                            .ok_or(Error::ShapeElementCountOverflow)?;
                    }
                }
            }
        }
        Ok(output.into_tensor())
    }
}

impl Eager<[&Tensor; 1], ()> for primitives::UniqueWithCounts {
    type Output = (Tensor, Tensor);

    fn eager(self, [this]: [&Tensor; 1], (): ()) -> Result<Self::Output> {
        numeric_type!(this.dtype(), |T| unique::<T>(this))
    }
}

impl Eager<(&Tensor, Option<&Tensor>), (usize, usize)> for primitives::BinCount {
    type Output = Tensor;

    fn eager(
        self,
        (this, weights): (&Tensor, Option<&Tensor>),
        (minlength, max_bins): (usize, usize),
    ) -> Result<Self::Output> {
        if this.rank() != 1 {
            return Err(Error::InvalidRank {
                expected: 1,
                actual: this.rank(),
            });
        }
        if !this.dtype().is_int() {
            return Err(Error::UnsupportedDTypeForOp {
                op: "bincount",
                dtype: this.dtype(),
            });
        }
        this.with_storage(|data, layout| {
            let label = |i| {
                usize::try_from(coordinate(data, i)?)
                    .map_err(|_| invalid("bincount", "labels must be nonnegative and fit usize"))
            };
            let mut bins = minlength;
            let visits = if layout.stride()[0] == 0 {
                1
            } else {
                layout.elem_count()
            };
            for i in layout.strided_index().take(visits) {
                bins = bins.max(
                    label(i)?
                        .checked_add(1)
                        .ok_or(Error::ShapeElementCountOverflow)?,
                );
            }
            if bins > max_bins {
                return Err(invalid(
                    "bincount",
                    "dense result exceeds max_bins; use unique_with_counts for sparse labels",
                ));
            }
            this.count_bins(bins, weights, |i| label(i).map(Some))
        })
    }
}

impl Eager<(&Tensor, Option<&Tensor>), (usize, Option<(f64, f64)>)> for primitives::Histogram {
    type Output = (Tensor, Tensor);

    fn eager(
        self,
        (this, weights): (&Tensor, Option<&Tensor>),
        (bins, range): (usize, Option<(f64, f64)>),
    ) -> Result<Self::Output> {
        if bins == 0 {
            return Err(invalid("histogram", "bins must be positive"));
        }
        let edge_count = bins
            .checked_add(1)
            .ok_or(Error::ShapeElementCountOverflow)?;
        let input = this.to_dtype(DType::F64)?;
        input.with_storage(|data, layout| {
            let data = data.as_slice::<f64>()?;
            let (lo, hi) = range.unwrap_or_else(|| {
                let mut lo = f64::INFINITY;
                let mut hi = f64::NEG_INFINITY;
                for i in layout.strided_index() {
                    let v = data[i];
                    if v.is_finite() {
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                }
                if lo > hi {
                    (0., 1.)
                } else if lo == hi {
                    (lo - 0.5, hi + 0.5)
                } else {
                    (lo, hi)
                }
            });
            if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                return Err(invalid("histogram", "expected a finite increasing range"));
            }
            let edges = Tensor::linspace(lo, hi, edge_count, true, this.device())?;
            let counts = edges.with_storage(|edges, _| {
                let edges = edges.as_slice::<f64>()?;
                if edges.windows(2).any(|w| w[0] >= w[1]) {
                    return Err(invalid(
                        "histogram",
                        "bin edges must be distinct at float64 precision",
                    ));
                }
                input.count_bins(bins, weights, |i| {
                    let value = data[i];
                    Ok(if (lo..=hi).contains(&value) {
                        Some((edges.partition_point(|x| *x <= value) - 1).min(bins - 1))
                    } else {
                        None
                    })
                })
            })?;
            Ok((counts, edges))
        })
    }
}
