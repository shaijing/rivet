//! Dense counts have an explicit bin limit. Sparse category counts scale
//! with the number of distinct labels rather than the largest label.
use super::Tensor;
use crate::cpu_backend::{index::coordinate, reductions::Number};
use crate::{DType, Error, Result, WithDType};
use std::{cmp::Ordering, collections::BTreeMap};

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

fn unique<T: Number + PartialOrd>(input: &Tensor) -> Result<(Tensor, Tensor)> {
    input.with_cpu_storage_inner(|storage, layout| {
        let data = T::cpu_storage_ref_as_slice(storage)?;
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
        Ok((
            Tensor::from_exact_iter(counts.keys().map(|key| key.0), counts.len(), input.device())?,
            Tensor::from_exact_iter(counts.values().copied(), counts.len(), input.device())?,
        ))
    })
}

fn invalid(op: &'static str, reason: &'static str) -> Error {
    Error::InvalidArgument { op, reason }
}

impl Tensor {
    /// Sorted distinct values and I64 frequencies over all logical elements.
    /// All NaNs are grouped in the final bin. Both signs of zero compare equal.
    pub fn unique_with_counts(&self) -> Result<(Self, Self)> {
        check_untracked!("unique_with_counts", self);
        if self.device().is_cuda() && self.dtype().is_float() {
            let sorted = self.flatten_all()?.sort(0, false)?;
            let n = sorted.elem_count();
            if n == 0 {
                return Ok((sorted, Self::zeros(0, DType::I64, self.device())?));
            }
            let changes = sorted
                .narrow(0, 0, n - 1)?
                .is_close(&sorted.narrow(0, 1, n - 1)?, 0., 0., true)?
                .logical_not()?;
            let start = Self::cat(&[&Self::ones(1, DType::U8, self.device())?, &changes], 0)?;
            let ids = start.argwhere()?.flatten_all()?;
            let values = sorted.index_select(&ids, 0)?;
            let offsets = ids.to_dtype(DType::F64)?;
            let end = Self::cat(
                &[
                    &offsets.narrow(0, 1, offsets.elem_count() - 1)?,
                    &Self::full(n as f64, 1, self.device())?,
                ],
                0,
            )?;
            return Ok((values, end.sub(&offsets)?.to_dtype(DType::I64)?));
        }
        numeric_type!(self.dtype(), |T| unique::<T>(self))
    }

    /// Count a vector of nonnegative labels. Weights produce F64 output.
    /// Use unique_with_counts for sparse labels above the chosen memory budget.
    pub fn bincount(
        &self,
        minlength: usize,
        weights: Option<&Self>,
        max_bins: usize,
    ) -> Result<Self> {
        check_untracked!("bincount", self, weights);
        if self.rank() != 1 {
            return Err(Error::InvalidRank {
                expected: 1,
                actual: self.rank(),
            });
        }
        if !self.dtype().is_int() {
            return Err(Error::UnsupportedDTypeForOp {
                op: "bincount",
                dtype: self.dtype(),
            });
        }
        self.with_cpu_storage_inner(|data, layout| {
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
            self.count_bins(bins, weights, |i| label(i).map(Some))
        })
    }

    /// Equal-width histogram and F64 bin edges. The final right edge is
    /// inclusive. Nonfinite data and out-of-range observations are ignored.
    pub fn histogram(
        &self,
        bins: usize,
        range: Option<(f64, f64)>,
        weights: Option<&Self>,
    ) -> Result<(Self, Self)> {
        check_untracked!("histogram", self, weights);
        if bins == 0 {
            return Err(invalid("histogram", "bins must be positive"));
        }
        let edge_count = bins
            .checked_add(1)
            .ok_or(Error::ShapeElementCountOverflow)?;
        let input = self.to_dtype(DType::F64)?;
        if self.device().is_cuda() {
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
            let finite = input.is_finite()?;
            let (lo, hi) = if let Some(range) = range {
                range
            } else if input.elem_count() == 0 || !finite.any()?.cpu()?.to_bool()? {
                (0., 1.)
            } else {
                let x = input.mask_select(&finite)?;
                let lo = x.min_all()?.cpu()?.to_scalar::<f64>()?;
                let hi = x.max_all()?.cpu()?.to_scalar::<f64>()?;
                if lo == hi {
                    (lo - 0.5, hi + 0.5)
                } else {
                    (lo, hi)
                }
            };
            if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                return Err(invalid("histogram", "expected a finite increasing range"));
            }
            let edges = Self::linspace(lo, hi, edge_count, true, self.device())?;
            let left = edges.narrow(0, 0, bins)?;
            let right = edges.narrow(0, 1, bins)?;
            if left.ge(&right)?.any()?.cpu()?.to_bool()? {
                return Err(invalid(
                    "histogram",
                    "bin edges must be distinct at float64 precision",
                ));
            }
            let valid = input.ge_scalar(lo)?.logical_and(&input.le_scalar(hi)?)?;
            let x = input.mask_select(&valid)?;
            let mut lower = x.zeros_like()?;
            let mut upper = Self::full(bins as f64, x.shape(), self.device())?;
            for _ in 0..(usize::BITS - bins.leading_zeros()) {
                let middle = lower.add(&upper)?.mul_scalar(0.5f64)?.floor()?;
                let edge = edges.index_select(&middle.to_dtype(DType::I64)?, 0)?;
                let go_right = x.ge(&edge)?;
                lower = go_right.where_cond(&middle, &lower)?;
                upper = go_right.where_cond(&upper, &middle)?;
            }
            let values = match weights {
                Some(w) => w.to_dtype(DType::F64)?.mask_select(&valid)?,
                None => x.ones_like()?,
            };
            let counts = Self::zeros(bins, DType::F64, self.device())?.index_add(
                &lower.to_dtype(DType::I64)?,
                &values,
                0,
            )?;
            return Ok((
                if weights.is_some() {
                    counts
                } else {
                    counts.to_dtype(DType::I64)?
                },
                edges,
            ));
        }
        input.with_cpu_storage_inner(|data, layout| {
            let data = f64::cpu_storage_ref_as_slice(data)?;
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
            let edges = Self::linspace(lo, hi, edge_count, true, self.device())?;
            let counts = edges.with_cpu_storage_inner(|edges, _| {
                let edges = f64::cpu_storage_ref_as_slice(edges)?;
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
        let storage = output.storage.cpu_mut()?;
        if let Some(weights) = weights {
            let dst = f64::cpu_storage_as_mut_slice(storage)?;
            weights
                .to_dtype(DType::F64)?
                .with_cpu_storage_inner(|w, layout| {
                    let vals = f64::cpu_storage_ref_as_slice(w)?;
                    for (i, j) in self.strided_index().zip(layout.strided_index()) {
                        if let Some(bin) = index(i)? {
                            dst[bin] += vals[j];
                        }
                    }
                    Ok(())
                })?;
        } else {
            let dst = i64::cpu_storage_as_mut_slice(storage)?;
            let (split, len, step) = self.layout().strided_suffix(0);
            for base in self.layout().block_offsets(split) {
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
