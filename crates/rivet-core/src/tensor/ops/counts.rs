//! Dense counts have an explicit bin limit. Sparse category counts scale
//! with the number of distinct labels rather than the largest label.

use crate::Result;
use crate::backend::xla::PjrtBufferExt;
use crate::tensor::Tensor;
use crate::tensor::ops::Eager;
use crate::{bind, primitives};

crate::tensor::ops::define_ops! { Counts;
    118: Histogram => Tensor::histogram, Kernel, Range(1, 2) -> Pair [bins, range] => special jvp(Custom) jet(Recurrence) ir(Histogram "rivet.histogram") lowering(Decomposition shared(all) => mask_counts);
    119: UniqueWithCounts => Tensor::unique_with_counts, Kernel, Fixed(1) -> Pair [] => special jvp(Zero) ir(Plain "rivet.unique_with_counts") lowering(Decomposition shared(all) => mask_counts);
    129: BinCount => Tensor::bincount, Kernel, Range(1, 2) -> Tensor [minlength, max_bins] => special jvp(Custom) jet(Recurrence) ir(BinCount "rivet.bincount") lowering(Decomposition shared(integer) => mask_counts);
}

impl Tensor {
    pub(crate) fn unique_len(&self) -> Result<usize> {
        self.with_storage(|storage, layout| {
            numeric_type!(self.dtype(), |T| Ok(rivet_kernels::counts::unique_len(
                rivet_kernels::buffer::StridedBufferRef::new(storage.as_slice::<T>()?, layout)?
            )?))
        })
    }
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
}

impl Eager<[&Tensor; 1], ()> for primitives::UniqueWithCounts {
    type Output = (Tensor, Tensor);
}

impl Eager<(&Tensor, Option<&Tensor>), (usize, usize)> for primitives::BinCount {
    type Output = Tensor;
}

impl Eager<(&Tensor, Option<&Tensor>), (usize, Option<(f64, f64)>)> for primitives::Histogram {
    type Output = (Tensor, Tensor);
}
