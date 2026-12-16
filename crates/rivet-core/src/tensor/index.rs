use super::Tensor;
use crate::{Error, Result};
use crate::{OpId, OpParams};

crate::tensor::ops::define_ops! { Index;
    IndexSelect => Tensor::index_select, Kernel, Fixed(2) -> Tensor [dim] => indexing, Structured;
    Gather => Tensor::gather, Kernel, Fixed(2) -> Tensor [dim] => indexing, Structured;
    Scatter => Tensor::scatter, Kernel, Fixed(3) -> Tensor [dim] => indexing, Structured;
    ScatterAdd => Tensor::scatter_add, Kernel, Fixed(3) -> Tensor [dim] => indexing, Structured;
    IndexAdd => Tensor::index_add, Kernel, Fixed(3) -> Tensor [dim] => indexing, Structured;
    SliceScatter => Tensor::slice_scatter, Kernel, Fixed(2) -> Tensor [dim, start] => preserve, Structured;
    Embedding => Tensor::embedding, Kernel, Fixed(2) -> Tensor [] => indexing, Structured;
    Flip => Tensor::flip, Kernel, Fixed(1) -> Tensor [dims] => preserve, Structured;
    Unfold => Tensor::unfold, View, Fixed(1) -> Tensor [dim, size, step] => view, unfold;
    SliceScatter0 => Tensor::slice_scatter0, Composite, Fixed(2) -> Tensor [start] => preserve, pair_index;
}

impl Tensor {
    /// Returns an overlapping sliding-window view along `dim`.
    pub fn unfold(&self, dim: usize, size: usize, step: usize) -> Result<Self> {
        self.with_shared_storage(self.layout().unfold(dim, size, step)?)
    }

    /// Reverses values along the selected dimensions into a fresh contiguous tensor.
    pub fn flip(&self, dims: &[usize]) -> Result<Self> {
        let dims = dims
            .iter()
            .map(|&dim| {
                self.dim(dim)?;
                Ok(dim as isize)
            })
            .collect::<Result<_>>()?;
        Self::apply_one(OpId::Flip, &[self], &OpParams::Dims(dims))
    }

    pub fn embedding(&self, indexes: &Self) -> Result<Self> {
        Self::apply_one(OpId::Embedding, &[self, indexes], &OpParams::None)
    }

    pub fn index_select(&self, indexes: &Self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        Self::apply_one(
            OpId::IndexSelect,
            &[self, indexes],
            &OpParams::Dim(dim as isize),
        )
    }

    pub fn gather(&self, indexes: &Self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        Self::apply_one(OpId::Gather, &[self, indexes], &OpParams::Dim(dim as isize))
    }

    pub fn scatter(&self, indexes: &Self, source: &Self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        Self::apply_one(
            OpId::Scatter,
            &[self, indexes, source],
            &OpParams::Dim(dim as isize),
        )
    }

    pub fn scatter_add(&self, indexes: &Self, source: &Self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        Self::apply_one(
            OpId::ScatterAdd,
            &[self, indexes, source],
            &OpParams::Dim(dim as isize),
        )
    }

    pub fn index_add(&self, indexes: &Self, source: &Self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        Self::apply_one(
            OpId::IndexAdd,
            &[self, indexes, source],
            &OpParams::Dim(dim as isize),
        )
    }

    pub fn slice_scatter(&self, source: &Self, dim: usize, start: usize) -> Result<Self> {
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
        self.slice_scatter(source, 0, start)
    }
}
