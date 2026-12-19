use crate::Result;
use crate::tensor::Tensor;
use crate::tensor::ops::Eager;
use crate::{bind, primitives};

crate::tensor::ops::define_ops! { Index;
    387: DynamicSlice => Tensor::dynamic_slice, Kernel, Fixed(2) -> Tensor [dims] => indexing jvp(Custom) jet(Linear) batch(DynamicSlice) ir(Dims "rivet.dynamic_slice") lowering(StableHlo shared(all) => index_order);
    388: BatchDynamicSlice => Tensor::batch_dynamic_slice, Kernel, Fixed(2) -> Tensor [dims] => indexing jvp(Custom) jet(Linear) batch(DynamicSlice) ir(Dims "rivet.batch_dynamic_slice") lowering(StableHlo shared(all) => index_order);
    27: IndexSelect => Tensor::index_select, Kernel, Fixed(2) -> Tensor [dim] => indexing, auto jvp(Custom) jet(Linear) batch(Gather) ir(Axis "rivet.index_select") lowering(Decomposition shared(all) => index_order);
    33: Gather => Tensor::gather, Kernel, Fixed(2) -> Tensor [dim] => indexing, auto jvp(Custom) jet(Linear) batch(Gather) ir(Axis "rivet.gather") lowering(Decomposition shared(all) => index_order);
    34: Scatter => Tensor::scatter, Kernel, Fixed(3) -> Tensor [dim] => indexing, auto jvp(Custom) jet(Linear) batch(Scatter) ir(Axis "rivet.scatter") lowering(Decomposition shared(all) => index_order);
    35: ScatterAdd => Tensor::scatter_add, Kernel, Fixed(3) -> Tensor [dim] => indexing, auto jvp(Custom) jet(Linear) batch(Scatter) ir(Axis "rivet.scatter_add") lowering(Decomposition shared(all) => index_order);
    36: IndexAdd => Tensor::index_add, Kernel, Fixed(3) -> Tensor [dim] => indexing, auto jvp(Custom) jet(Linear) batch(Scatter) ir(Axis "rivet.index_add") lowering(Decomposition shared(all) => index_order);
    37: SliceScatter => Tensor::slice_scatter, Kernel, Fixed(2) -> Tensor [dim, start] => preserve jvp(Custom) jet(Linear) batch(Scatter) ir(SliceScatter "rivet.slice_scatter") lowering(Decomposition shared(all));
    38: Embedding => Tensor::embedding, Kernel, Fixed(2) -> Tensor [] => indexing, auto jvp(Custom) jet(Linear) batch(Gather) ir(Plain "rivet.embedding") lowering(Decomposition shared(all) => index_order);
    /// Reverses values along the selected dimensions into a fresh contiguous tensor.
    282: Flip => Tensor::flip, Kernel, Fixed(1) -> Tensor [dims] => preserve host(all) jvp(Linear) batch(Reverse) ir(Dims "rivet.flip") lowering(StableHlo shared(all));
    283: Unfold => Tensor::unfold, View, Fixed(1) -> Tensor [dim, size, step] => view jvp(Linear) batch(Slice) ir(Unfold "rivet.unfold") lowering(Decomposition, cpu_all);
    310: SliceScatter0 => Tensor::slice_scatter0, Composite, Fixed(2) -> Tensor [start] => preserve jvp(Custom) jet(Linear) batch(Scatter) ir(Index "rivet.slice_scatter0") lowering(Decomposition shared(all));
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

impl Eager<[&Tensor; 2], &[usize]> for primitives::DynamicSlice {
    type Output = Tensor;
}
impl Eager<[&Tensor; 2], &[usize]> for primitives::BatchDynamicSlice {
    type Output = Tensor;
}

impl Tensor {
    /// Slice the first K axes using an I32/I64 vector of K starts.
    /// Starts clamp to the nearest fitting window. Trailing axes are preserved.
    pub fn dynamic_slice(&self, starts: &Tensor, sizes: &[usize]) -> Result<Self> {
        bind(primitives::DynamicSlice, [self, starts], sizes)
    }

    /// Slice K axes after the batch axis with independent [B,K] starts.
    pub fn batch_dynamic_slice(&self, starts: &Tensor, sizes: &[usize]) -> Result<Self> {
        bind(primitives::BatchDynamicSlice, [self, starts], sizes)
    }

    /// Gather coordinates of shape [B,...,K] within each batch element.
    pub fn batch_gather(&self, indices: &Tensor) -> Result<Self> {
        use crate::{DType, Error};
        let dims = indices.dims();
        if dims.len() < 2
            || self.rank() < 2
            || dims[0] != self.dims()[0]
            || !(1..self.rank()).contains(&dims[dims.len() - 1])
            || !matches!(indices.dtype(), DType::I32 | DType::I64)
        {
            return Err(Error::InvalidArgument {
                op: "batch_gather",
                reason: "expected I32/I64 [B,...,K] indices with 1 <= K < input rank",
            });
        }
        self.gather_nd(&indices.batch_coordinates()?)
    }

    /// Prefix each validated [B,...,K] tuple with its sample number.
    pub(in crate::tensor) fn batch_coordinates(&self) -> Result<Self> {
        use crate::{DType, Error};
        let dims = self.dims();
        let mut shape = vec![1; dims.len()];
        shape[0] = dims[0];
        let mut target = dims.to_vec();
        target[dims.len() - 1] = 1;
        let batch = Tensor::arange(
            0i64,
            i64::try_from(dims[0]).map_err(|_| Error::RangeOverflow)?,
            self.device(),
        )?
        .reshape(shape)?
        .broadcast_as(target)?;
        Tensor::cat(&[&batch, &self.to_dtype(DType::I64)?], dims.len() - 1)
    }
}
