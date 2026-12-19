use crate::tensor::Tensor;
use crate::tensor::ops::Eager;
use crate::{Error, Result};
use crate::{bind, primitives};

crate::tensor::ops::define_ops! { Index;
    27: IndexSelect => Tensor::index_select, Kernel, Fixed(2) -> Tensor [dim] => indexing, Structured, auto jvp(Custom) jet(Linear) ir(Axis "rivet.index_select") lowering(Decomposition shared(all) => index_order);
    33: Gather => Tensor::gather, Kernel, Fixed(2) -> Tensor [dim] => indexing, Structured, auto jvp(Custom) jet(Linear) ir(Axis "rivet.gather") lowering(Decomposition shared(all) => index_order);
    34: Scatter => Tensor::scatter, Kernel, Fixed(3) -> Tensor [dim] => indexing, Structured, auto jvp(Custom) jet(Linear) ir(Axis "rivet.scatter") lowering(Decomposition shared(all) => index_order);
    35: ScatterAdd => Tensor::scatter_add, Kernel, Fixed(3) -> Tensor [dim] => indexing, Structured, auto jvp(Custom) jet(Linear) ir(Axis "rivet.scatter_add") lowering(Decomposition shared(all) => index_order);
    36: IndexAdd => Tensor::index_add, Kernel, Fixed(3) -> Tensor [dim] => indexing, Structured, auto jvp(Custom) jet(Linear) ir(Axis "rivet.index_add") lowering(Decomposition shared(all) => index_order);
    37: SliceScatter => Tensor::slice_scatter, Kernel, Fixed(2) -> Tensor [dim, start] => preserve, Structured jvp(Custom) jet(Linear) ir(SliceScatter "rivet.slice_scatter") lowering(Decomposition shared(all));
    38: Embedding => Tensor::embedding, Kernel, Fixed(2) -> Tensor [] => indexing, Structured, auto jvp(Custom) jet(Linear) ir(Plain "rivet.embedding") lowering(Decomposition shared(all) => index_order);
    /// Reverses values along the selected dimensions into a fresh contiguous tensor.
    282: Flip => Tensor::flip, Kernel, Fixed(1) -> Tensor [dims] => preserve, Structured, auto jvp(Linear) ir(Dims "rivet.flip") lowering(StableHlo, cpu);
    283: Unfold => Tensor::unfold, View, Fixed(1) -> Tensor [dim, size, step] => view, NoKernel jvp(Linear) ir(Unfold "rivet.unfold") lowering(Decomposition, cpu);
    310: SliceScatter0 => Tensor::slice_scatter0, Composite, Fixed(2) -> Tensor [start] => preserve, NoKernel jvp(Custom) jet(Linear) ir(Index "rivet.slice_scatter0") lowering(Decomposition shared(all));
}

impl Tensor {
    /// Returns an overlapping sliding-window view along `dim`.
    pub fn unfold(&self, dim: usize, size: usize, step: usize) -> Result<Self> {
        bind(primitives::Unfold, [self], (dim, size, step))
    }

    pub fn slice_scatter(&self, source: &Self, dim: usize, start: usize) -> Result<Self> {
        bind(primitives::SliceScatter, [self, source], (dim, start))
    }

    pub fn slice_scatter0(&self, source: &Self, start: usize) -> Result<Self> {
        bind(primitives::SliceScatter0, [self, source], start)
    }
}

impl Eager<[&Tensor; 1], (usize, usize, usize)> for primitives::Unfold {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (dim, size, step): (usize, usize, usize),
    ) -> Result<Self::Output> {
        this.with_shared_storage(this.layout()?.unfold(dim, size, step)?)
    }
}

impl Eager<[&Tensor; 2], (usize, usize)> for primitives::SliceScatter {
    type Output = Tensor;

    fn eager(
        self,
        [this, source]: [&Tensor; 2],
        (dim, start): (usize, usize),
    ) -> Result<Self::Output> {
        this.dim(dim)?;
        if this.dtype() != source.dtype() {
            return Err(Error::DTypeMismatch {
                lhs: this.dtype(),
                rhs: source.dtype(),
            });
        }
        if !this.device().same_device(source.device()) {
            return Err(Error::DeviceMismatch);
        }
        if this.rank() != source.rank() {
            return Err(Error::ShapeMismatchBinary {
                lhs: this.dims().to_vec(),
                rhs: source.dims().to_vec(),
            });
        }
        for axis in 0..this.rank() {
            if axis != dim && this.dims()[axis] != source.dims()[axis] {
                return Err(Error::ShapeMismatchBinary {
                    lhs: this.dims().to_vec(),
                    rhs: source.dims().to_vec(),
                });
            }
        }
        let source_len = source.dims()[dim];
        if start > this.dims()[dim] || source_len > this.dims()[dim] - start {
            return Err(Error::InvalidNarrow {
                dim,
                start,
                len: source_len,
                dim_size: this.dims()[dim],
            });
        }
        let before = this.narrow(dim, 0, start)?;
        let after = this.narrow(
            dim,
            start + source_len,
            this.dims()[dim] - start - source_len,
        )?;
        Tensor::cat(&[&before, source, &after], dim)
    }
}

impl Eager<[&Tensor; 2], usize> for primitives::SliceScatter0 {
    type Output = Tensor;

    fn eager(self, [this, source]: [&Tensor; 2], start: usize) -> Result<Self::Output> {
        this.slice_scatter(source, 0, start)
    }
}
