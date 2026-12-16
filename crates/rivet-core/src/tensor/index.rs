use super::Tensor;
use crate::Storage;
use crate::{Error, Result, Shape};

crate::tensor::ops::define_ops! { Index;
    IndexSelect => Tensor::index_select, Kernel, Fixed(2) -> Tensor [dim] => indexing, pair_axis;
    Gather => Tensor::gather, Kernel, Fixed(2) -> Tensor [dim] => indexing, pair_axis;
    Scatter => Tensor::scatter, Kernel, Fixed(3) -> Tensor [dim] => indexing, triple_axis;
    ScatterAdd => Tensor::scatter_add, Kernel, Fixed(3) -> Tensor [dim] => indexing, triple_axis;
    IndexAdd => Tensor::index_add, Kernel, Fixed(3) -> Tensor [dim] => indexing, triple_axis;
    SliceScatter => Tensor::slice_scatter, Kernel, Fixed(2) -> Tensor [dim, start] => preserve;
    Embedding => Tensor::embedding, Kernel, Fixed(2) -> Tensor [] => indexing, binary;
    Flip => Tensor::flip, Kernel, Fixed(1) -> Tensor [dims] => preserve, axes;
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
        let storage = self.storage();
        let storage = Storage::flip(storage, self.layout(), dims)?;
        Self::from_exact_owned_storage(storage, self.shape().clone())
    }

    fn validate_index_select(&self, indexes: &Self, dim: usize) -> Result<()> {
        self.dim(dim)?;
        if indexes.rank() != 1 {
            return Err(Error::InvalidRank {
                expected: 1,
                actual: indexes.rank(),
            });
        }
        if !self.device().same_device(indexes.device()) {
            return Err(Error::DeviceMismatch);
        }
        Ok(())
    }

    pub fn index_select(&self, indexes: &Self, dim: usize) -> Result<Self> {
        self.validate_index_select(indexes, dim)?;
        let storage = self.storage();
        let indexes_storage = indexes.storage();
        let storage = Storage::index_select(
            storage,
            self.layout(),
            indexes_storage,
            indexes.layout(),
            dim,
        )?;
        let mut dims = self.dims().to_vec();
        dims[dim] = indexes.dims()[0];
        Self::from_exact_owned_storage(storage, Shape::from(dims))
    }

    pub fn gather(&self, indexes: &Self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        if self.rank() != indexes.rank() {
            return Err(Error::ShapeMismatchBinary {
                lhs: self.dims().to_vec(),
                rhs: indexes.dims().to_vec(),
            });
        }
        if !self.device().same_device(indexes.device()) {
            return Err(Error::DeviceMismatch);
        }
        for axis in 0..self.rank() {
            if axis != dim && indexes.dims()[axis] > self.dims()[axis] {
                return Err(Error::ShapeMismatchBinary {
                    lhs: self.dims().to_vec(),
                    rhs: indexes.dims().to_vec(),
                });
            }
        }
        let storage = self.storage();
        let indexes_storage = indexes.storage();
        let storage = Storage::gather(
            storage,
            self.layout(),
            indexes_storage,
            indexes.layout(),
            dim,
        )?;
        Self::from_exact_owned_storage(storage, indexes.shape().clone())
    }

    pub fn embedding(&self, indexes: &Self) -> Result<Self> {
        if self.rank() != 2 || indexes.rank() != 1 {
            return Err(Error::ShapeMismatchBinary {
                lhs: self.dims().to_vec(),
                rhs: indexes.dims().to_vec(),
            });
        }
        self.index_select(indexes, 0)
    }

    fn validate_scatter(&self, indexes: &Self, source: &Self, dim: usize) -> Result<()> {
        self.dim(dim)?;
        if self.dtype() != source.dtype() {
            return Err(Error::DTypeMismatch {
                lhs: self.dtype(),
                rhs: source.dtype(),
            });
        }
        if !self.device().same_device(indexes.device())
            || !self.device().same_device(source.device())
        {
            return Err(Error::DeviceMismatch);
        }
        if self.rank() != source.rank() || indexes.dims() != source.dims() {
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
        Ok(())
    }

    fn scatter_impl(&self, indexes: &Self, source: &Self, dim: usize, add: bool) -> Result<Self> {
        self.validate_scatter(indexes, source, dim)?;
        let storage = Storage::scatter(
            (self.storage(), self.layout()),
            (indexes.storage(), indexes.layout()),
            (source.storage(), source.layout()),
            dim,
            add,
        )?;
        Self::from_exact_owned_storage(storage, self.shape().clone())
    }

    pub fn scatter(&self, indexes: &Self, source: &Self, dim: usize) -> Result<Self> {
        self.scatter_impl(indexes, source, dim, false)
    }

    pub fn scatter_add(&self, indexes: &Self, source: &Self, dim: usize) -> Result<Self> {
        self.scatter_impl(indexes, source, dim, true)
    }

    fn validate_index_add(&self, indexes: &Self, source: &Self, dim: usize) -> Result<()> {
        self.dim(dim)?;
        if self.dtype() != source.dtype() {
            return Err(Error::DTypeMismatch {
                lhs: self.dtype(),
                rhs: source.dtype(),
            });
        }
        if !self.device().same_device(indexes.device())
            || !self.device().same_device(source.device())
        {
            return Err(Error::DeviceMismatch);
        }
        if indexes.rank() != 1
            || self.rank() != source.rank()
            || source.dims()[dim] != indexes.dims()[0]
        {
            return Err(Error::ShapeMismatchBinary {
                lhs: indexes.dims().to_vec(),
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
        Ok(())
    }

    pub fn index_add(&self, indexes: &Self, source: &Self, dim: usize) -> Result<Self> {
        self.validate_index_add(indexes, source, dim)?;
        let storage = self.storage();
        let indexes_storage = indexes.storage();
        let source_storage = source.storage();
        let storage = Storage::index_add(
            storage,
            self.layout(),
            indexes_storage,
            indexes.layout(),
            source_storage,
            source.layout(),
            dim,
        )?;
        Self::from_exact_owned_storage(storage, self.shape().clone())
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
