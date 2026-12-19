use crate::Result;
use crate::tensor::Tensor;
use crate::tensor::ops::Eager;
use crate::{bind, primitives};

crate::tensor::ops::define_ops! { Index;
    27: IndexSelect => Tensor::index_select, Kernel, Fixed(2) -> Tensor [dim] => indexing, auto jvp(Custom) jet(Linear) ir(Axis "rivet.index_select") lowering(Decomposition shared(all) => index_order);
    33: Gather => Tensor::gather, Kernel, Fixed(2) -> Tensor [dim] => indexing, auto jvp(Custom) jet(Linear) ir(Axis "rivet.gather") lowering(Decomposition shared(all) => index_order);
    34: Scatter => Tensor::scatter, Kernel, Fixed(3) -> Tensor [dim] => indexing, auto jvp(Custom) jet(Linear) ir(Axis "rivet.scatter") lowering(Decomposition shared(all) => index_order);
    35: ScatterAdd => Tensor::scatter_add, Kernel, Fixed(3) -> Tensor [dim] => indexing, auto jvp(Custom) jet(Linear) ir(Axis "rivet.scatter_add") lowering(Decomposition shared(all) => index_order);
    36: IndexAdd => Tensor::index_add, Kernel, Fixed(3) -> Tensor [dim] => indexing, auto jvp(Custom) jet(Linear) ir(Axis "rivet.index_add") lowering(Decomposition shared(all) => index_order);
    37: SliceScatter => Tensor::slice_scatter, Kernel, Fixed(2) -> Tensor [dim, start] => preserve jvp(Custom) jet(Linear) ir(SliceScatter "rivet.slice_scatter") lowering(Decomposition shared(all));
    38: Embedding => Tensor::embedding, Kernel, Fixed(2) -> Tensor [] => indexing, auto jvp(Custom) jet(Linear) ir(Plain "rivet.embedding") lowering(Decomposition shared(all) => index_order);
    /// Reverses values along the selected dimensions into a fresh contiguous tensor.
    282: Flip => Tensor::flip, Kernel, Fixed(1) -> Tensor [dims] => preserve host(all) jvp(Linear) ir(Dims "rivet.flip") lowering(StableHlo, cpu_all);
    283: Unfold => Tensor::unfold, View, Fixed(1) -> Tensor [dim, size, step] => view jvp(Linear) ir(Unfold "rivet.unfold") lowering(Decomposition, cpu_all);
    310: SliceScatter0 => Tensor::slice_scatter0, Composite, Fixed(2) -> Tensor [start] => preserve jvp(Custom) jet(Linear) ir(Index "rivet.slice_scatter0") lowering(Decomposition shared(all));
}

impl Tensor {
    /// Reverse the selected axes into a contiguous allocation.
    pub fn flip(&self, dims: &[usize]) -> Result<Self> {
        bind(primitives::Flip, [self], dims)
    }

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
}

impl Eager<[&Tensor; 2], usize> for primitives::SliceScatter0 {
    type Output = Tensor;

    fn eager(self, [this, source]: [&Tensor; 2], start: usize) -> Result<Self::Output> {
        this.slice_scatter(source, 0, start)
    }
}

impl Eager<[&Tensor; 1], &[usize]> for primitives::Flip {
    type Output = Tensor;
    fn eager(self, [x]: [&Tensor; 1], axes: &[usize]) -> Result<Tensor> {
        let layout = x.layout()?;
        let mut forward = layout.stride().to_vec();
        let mut reverse = vec![0; x.rank()];
        for &dim in axes {
            x.dim(dim)?;
            std::mem::swap(&mut forward[dim], &mut reverse[dim]);
        }
        // Split the address into increasing and decreasing components.
        let mut origin = layout.start_offset();
        if x.elem_count() != 0 {
            for (&n, &step) in x.dims().iter().zip(&reverse) {
                origin += (n - 1) * step;
            }
        }
        let inc = crate::host::StridedIndex::new(x.dims(), &forward, origin);
        let dec = crate::host::StridedIndex::new(x.dims(), &reverse, 0);
        numeric_type!(x.dtype(), |T| {
            let data = x.storage()?.as_slice::<T>()?;
            Tensor::from_exact_iter(inc.zip(dec).map(|(a, b)| data[a - b]), x.dims(), x.device())
        })
    }
}
