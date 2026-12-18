use crate::tensor::Tensor;
use crate::{Error, Result};

crate::tensor::ops::define_ops! { Index;
    27: IndexSelect => Tensor::index_select, Kernel, Fixed(2) -> Tensor [dim] => indexing, Structured, auto;
    33: Gather => Tensor::gather, Kernel, Fixed(2) -> Tensor [dim] => indexing, Structured, auto;
    34: Scatter => Tensor::scatter, Kernel, Fixed(3) -> Tensor [dim] => indexing, Structured, auto;
    35: ScatterAdd => Tensor::scatter_add, Kernel, Fixed(3) -> Tensor [dim] => indexing, Structured, auto;
    36: IndexAdd => Tensor::index_add, Kernel, Fixed(3) -> Tensor [dim] => indexing, Structured, auto;
    37: SliceScatter => Tensor::slice_scatter, Kernel, Fixed(2) -> Tensor [dim, start] => preserve, Structured;
    38: Embedding => Tensor::embedding, Kernel, Fixed(2) -> Tensor [] => indexing, Structured, auto;
    /// Reverses values along the selected dimensions into a fresh contiguous tensor.
    282: Flip => Tensor::flip, Kernel, Fixed(1) -> Tensor [dims] => preserve, Structured, auto;
    283: Unfold => Tensor::unfold, View, Fixed(1) -> Tensor [dim, size, step] => view, unfold;
    310: SliceScatter0 => Tensor::slice_scatter0, Composite, Fixed(2) -> Tensor [start] => preserve, pair_index;
}

impl Tensor {
    /// Returns an overlapping sliding-window view along `dim`.
    pub fn unfold(&self, dim: usize, size: usize, step: usize) -> Result<Self> {
        let _scope = defs::Unfold.enter();
        self.with_shared_storage(self.layout().unfold(dim, size, step)?)
    }

    pub fn slice_scatter(&self, source: &Self, dim: usize, start: usize) -> Result<Self> {
        let _scope = defs::SliceScatter.enter();
        self.dim(dim)?;
        if self.dtype() != source.dtype() {
            return Err(Error::DTypeMismatch {
                lhs: self.dtype(),
                rhs: source.dtype(),
            });
        }
        if !self.device().same_device(source.device()) {
            return Err(Error::DeviceMismatch);
        }
        if self.rank() != source.rank() {
            return Err(Error::ShapeMismatchBinary {
                lhs: self.dims().to_vec(),
                rhs: source.dims().to_vec(),
            });
        }
        for axis in 0..self.rank() {
            if axis != dim && self.dims()[axis] != source.dims()[axis] {
                return Err(Error::ShapeMismatchBinary {
                    lhs: self.dims().to_vec(),
                    rhs: source.dims().to_vec(),
                });
            }
        }
        let source_len = source.dims()[dim];
        if start > self.dims()[dim] || source_len > self.dims()[dim] - start {
            return Err(Error::InvalidNarrow {
                dim,
                start,
                len: source_len,
                dim_size: self.dims()[dim],
            });
        }
        let before = self.narrow(dim, 0, start)?;
        let after = self.narrow(
            dim,
            start + source_len,
            self.dims()[dim] - start - source_len,
        )?;
        Tensor::cat(&[&before, source, &after], dim)
    }

    pub fn slice_scatter0(&self, source: &Self, start: usize) -> Result<Self> {
        let _scope = defs::SliceScatter0.enter();
        self.slice_scatter(source, 0, start)
    }
}
