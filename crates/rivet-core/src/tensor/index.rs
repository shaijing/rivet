use super::Tensor;
#[cfg(feature = "autograd")]
use crate::autograd::IndexRule;
use crate::storage::Storage;
use crate::{Error, Result, Shape};

impl Tensor {
    /// Returns an overlapping sliding-window view along `dim`.
    pub fn unfold(&self, dim: usize, size: usize, step: usize) -> Result<Self> {
        let output = self.with_shared_storage(self.layout().unfold(dim, size, step)?)?;
        #[cfg(feature = "autograd")]
        let output = output.record_index(self, || {
            Ok(IndexRule::Unfold {
                dim,
                output_size: self.dims()[dim],
                // A step larger than the axis can only produce one
                // nonempty window. Avoid overflow on a broadcast parent.
                step: step.min(self.dims()[dim]),
            })
        })?;
        Ok(output)
    }

    /// Reverses values along the selected dimensions into a fresh contiguous tensor.
    pub fn flip(&self, dims: &[usize]) -> Result<Self> {
        let storage = self.storage();
        let storage = Storage::flip(storage, self.layout(), dims)?;
        let output = Self::from_exact_owned_storage(storage, self.shape().clone())?;
        #[cfg(feature = "autograd")]
        let output =
            output.record_shape(self, || crate::autograd::ShapeRule::Flip(dims.to_vec()))?;
        Ok(output)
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
        check_untracked!("index_select", indexes);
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
        let output = Self::from_exact_owned_storage(storage, Shape::from(dims))?;
        #[cfg(feature = "autograd")]
        let output = output.record_index(self, || {
            Ok(IndexRule::Gather {
                input: self.shape().clone(),
                indexes: indexes.save_value("index_select")?,
                dim,
            })
        })?;
        Ok(output)
    }

    pub fn gather(&self, indexes: &Self, dim: usize) -> Result<Self> {
        check_untracked!("gather", indexes);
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
        let output = Self::from_exact_owned_storage(storage, indexes.shape().clone())?;
        #[cfg(feature = "autograd")]
        let output = output.record_index(self, || {
            Ok(IndexRule::Gather {
                input: self.shape().clone(),
                indexes: indexes.save_value("gather")?,
                dim,
            })
        })?;
        Ok(output)
    }

    pub fn embedding(&self, indexes: &Self) -> Result<Self> {
        check_untracked!("embedding", indexes);
        if self.rank() != 2 || indexes.rank() != 1 {
            return Err(Error::ShapeMismatchBinary {
                lhs: self.dims().to_vec(),
                rhs: indexes.dims().to_vec(),
            });
        }
        self.index_select(indexes, 0)
    }

    fn validate_scatter(
        &self,
        indexes: &Self,
        source: &Self,
        dim: usize,
        allow_prefix: bool,
    ) -> Result<()> {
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
            if axis != dim
                && (source.dims()[axis] > self.dims()[axis]
                    || (!allow_prefix && source.dims()[axis] != self.dims()[axis]))
            {
                return Err(Error::ShapeMismatchBinary {
                    lhs: self.dims().to_vec(),
                    rhs: source.dims().to_vec(),
                });
            }
        }
        Ok(())
    }

    // Gather can visit a prefix of each non-index axis. The scatter kernel
    // already addresses the full destination using logical coordinates.
    #[cfg(feature = "autograd")]
    pub(crate) fn scatter_add_gather(
        &self,
        indexes: &Self,
        source: &Self,
        dim: usize,
    ) -> Result<Self> {
        self.validate_scatter(indexes, source, dim, true)?;
        self.scatter_impl(indexes, source, dim, true)
    }

    fn scatter_impl(&self, indexes: &Self, source: &Self, dim: usize, add: bool) -> Result<Self> {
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
        check_untracked!("scatter", self, indexes, source);
        self.validate_scatter(indexes, source, dim, false)?;
        self.scatter_impl(indexes, source, dim, false)
    }

    pub fn scatter_add(&self, indexes: &Self, source: &Self, dim: usize) -> Result<Self> {
        check_untracked!("scatter_add", self, indexes, source);
        self.validate_scatter(indexes, source, dim, false)?;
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
        check_untracked!("index_add", self, indexes, source);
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
        check_untracked!("slice_scatter", self, source);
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
        check_untracked!("slice_scatter0", self, source);
        self.slice_scatter(source, 0, start)
    }
}
