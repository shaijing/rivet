//! A fixed coordinate map and its additive transpose. Keep both shapes so
//! the transpose of a prefix gather restores the unvisited suffix as zeros.
use super::TensorSpec;
use crate::cpu_backend::index::IndexElement;
use crate::{CpuStorageRef, Error, Layout, Result, Shape, Tensor};
use std::sync::Arc;

#[derive(Debug)]
struct Plan {
    full: Shape,
    selected: Shape,
    indexes: Tensor,
    dim: usize,
    select: bool,
}

/// A checked, fixed integer index map. The transpose accumulates duplicates
/// into a zero base. Use Primitive::IndexedAdd for a separate base operand.
#[derive(Clone, Debug)]
pub struct IndexAction {
    plan: Arc<Plan>,
    transpose: bool,
    placement: bool,
}

fn mismatch(lhs: &Shape, rhs: &Shape) -> Error {
    Error::ShapeMismatchBinary {
        lhs: lhs.dims().to_vec(),
        rhs: rhs.dims().to_vec(),
    }
}

fn bounds<I: IndexElement>(
    ids: &[I],
    layout: &Layout,
    size: usize,
    empty: bool,
    op: &'static str,
) -> Result<()> {
    if empty {
        return Ok(());
    }
    for offset in layout.strided_index() {
        let index = ids[offset].to_index(op)?;
        if index >= size {
            return Err(Error::InvalidIndex { op, index, size });
        }
    }
    Ok(())
}

impl IndexAction {
    /// Construct an index_select (shared vector) or gather (one coordinate
    /// per result element) from the full input shape.
    pub fn new(input: &Shape, indexes: &Tensor, dim: usize, select: bool) -> Result<Self> {
        let op = if select { "index_select" } else { "gather" };
        let size = *input.dims().get(dim).ok_or(Error::InvalidDim {
            dim,
            rank: input.rank(),
        })?;
        let rank = if select { 1 } else { input.rank() };
        if indexes.rank() != rank {
            return Err(Error::InvalidRank {
                expected: rank,
                actual: indexes.rank(),
            });
        }
        let selected = if select {
            let mut dims = input.dims().to_vec();
            dims[dim] = indexes.dims()[0];
            Shape::from(dims)
        } else {
            if (0..rank).any(|i| i != dim && indexes.dims()[i] > input.dims()[i]) {
                return Err(mismatch(input, indexes.shape()));
            }
            indexes.shape().clone()
        };
        input.checked_elem_count()?;
        let empty = selected.checked_elem_count()? == 0;
        // Validate once at capture. Abstract evaluation and transposition
        // subsequently use metadata only. Empty lanes never read the vector.
        indexes.with_cpu_storage(|storage, layout| match storage {
            CpuStorageRef::U8(ids) => bounds(ids, layout, size, empty, op),
            CpuStorageRef::U32(ids) => bounds(ids, layout, size, empty, op),
            CpuStorageRef::I16(ids) => bounds(ids, layout, size, empty, op),
            CpuStorageRef::I32(ids) => bounds(ids, layout, size, empty, op),
            CpuStorageRef::I64(ids) => bounds(ids, layout, size, empty, op),
            _ => Err(Error::UnsupportedDTypeForOp {
                op,
                dtype: indexes.dtype(),
            }),
        })?;
        // Holding the detached handle keeps its storage shared and read-only.
        Ok(Self::recorded(input, &selected, indexes, dim, select))
    }

    // A successful eager kernel already validated the indices. Avoid a
    // second scan, especially for a large read with a dense index tensor.
    pub(in crate::autograd) fn recorded(
        input: &Shape,
        selected: &Shape,
        indexes: &Tensor,
        dim: usize,
        select: bool,
    ) -> Self {
        Self {
            plan: Arc::new(Plan {
                full: input.clone(),
                selected: selected.clone(),
                indexes: indexes.clone(),
                dim,
                select,
            }),
            transpose: false,
            placement: false,
        }
    }

    // Stack components occupy disjoint slices. Adding to -0 preserves
    // both zero signs at a written position. Ordinary scatters start at +0.
    pub(in crate::autograd) fn placement(shape: &Shape, ids: &Tensor, dim: usize) -> Result<Self> {
        Ok(Self {
            transpose: true,
            placement: true,
            ..Self::new(shape, ids, dim, true)?
        })
    }

    pub(in crate::autograd::ir) fn is_placement(&self) -> bool {
        self.placement
    }

    pub(super) fn bytes(&self) -> usize {
        self.plan.indexes.storage_bytes()
    }

    pub(super) fn select(&self) -> bool {
        self.plan.select
    }

    pub fn transpose(&self) -> Self {
        Self {
            plan: self.plan.clone(),
            transpose: !self.transpose,
            placement: self.placement,
        }
    }

    pub fn name(&self) -> &'static str {
        match (self.plan.select, self.transpose) {
            (true, false) => "index_select",
            (false, false) => "gather",
            (true, true) => "index_add",
            (false, true) => "scatter_add",
        }
    }

    pub(in crate::autograd::ir) fn key(&self) -> (u64, usize, &[usize], bool) {
        (
            self.plan.indexes.id().as_u64(),
            self.plan.dim,
            self.plan.full.dims(),
            self.placement,
        )
    }

    pub(in crate::autograd::ir) fn batched(&self, size: usize) -> Result<Self> {
        let p = &self.plan;
        let leading = |shape: &Shape| {
            let mut dims = shape.dims().to_vec();
            dims.insert(0, size);
            Shape::from(dims)
        };
        let selected = leading(&p.selected);
        let indexes = if p.select {
            p.indexes.clone()
        } else {
            p.indexes.broadcast_as(&selected)?
        };
        Ok(Self {
            plan: Arc::new(Plan {
                full: leading(&p.full),
                selected,
                indexes,
                dim: p.dim + 1,
                select: p.select,
            }),
            transpose: self.transpose,
            placement: self.placement,
        })
    }

    pub(in crate::autograd::ir) fn infer(&self, input: &TensorSpec) -> Result<TensorSpec> {
        let p = &self.plan;
        let (from, to) = if self.transpose {
            (&p.selected, &p.full)
        } else {
            (&p.full, &p.selected)
        };
        if &input.shape != from {
            return Err(mismatch(from, &input.shape));
        }
        if !input.device.same_device(p.indexes.device()) {
            return Err(Error::DeviceMismatch);
        }
        TensorSpec::new(to, input.dtype, input.device.clone())
    }

    pub(in crate::autograd::ir) fn infer_add(
        &self,
        base: &TensorSpec,
        source: &TensorSpec,
    ) -> Result<TensorSpec> {
        if !self.transpose {
            return Err(Error::InvalidArgument {
                op: self.name(),
                reason: "indexed addition requires a transposed index map",
            });
        }
        let output = self.infer(source)?;
        if output.shape != base.shape {
            return Err(mismatch(&output.shape, &base.shape));
        }
        // The public binary operation requires complete non-index axes.
        if (0..base.shape.rank())
            .any(|i| i != self.plan.dim && base.shape.dims()[i] != source.shape.dims()[i])
        {
            return Err(mismatch(&base.shape, &source.shape));
        }
        Ok(output)
    }

    pub(in crate::autograd::ir) fn execute(&self, input: &Tensor) -> Result<Tensor> {
        let p = &self.plan;
        self.infer(&TensorSpec::of(input))?;
        if self.transpose {
            let zero = if self.placement {
                super::Primitive::Scalar(-0., input.dtype()).execute(&[])?
            } else {
                Tensor::zeros((), input.dtype(), input.device())?
            };
            let zeros = zero.broadcast_as(&p.full)?;
            if p.select {
                zeros.index_add(&p.indexes, input, p.dim)
            } else {
                zeros.scatter_add_gather(&p.indexes, input, p.dim)
            }
        } else if p.select {
            input.index_select(&p.indexes, p.dim)
        } else {
            input.gather(&p.indexes, p.dim)
        }
    }

    pub(in crate::autograd::ir) fn execute_add(
        &self,
        base: &Tensor,
        source: &Tensor,
    ) -> Result<Tensor> {
        self.infer_add(&TensorSpec::of(base), &TensorSpec::of(source))?;
        let p = &self.plan;
        if p.select {
            base.index_add(&p.indexes, source, p.dim)
        } else {
            base.scatter_add(&p.indexes, source, p.dim)
        }
    }
}

impl IndexAction {
    pub(in crate::autograd::ir) fn native_parts(
        &self,
    ) -> (&Shape, &Shape, &Tensor, usize, bool, bool) {
        let p = &self.plan;
        (
            &p.full,
            &p.selected,
            &p.indexes,
            p.dim,
            p.select,
            self.transpose,
        )
    }
}
