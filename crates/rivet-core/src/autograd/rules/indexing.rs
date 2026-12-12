//! Pullbacks scatter into the immediate input's logical row-major coordinates.
//! Never use storage offsets from a sliced, broadcast or transposed parent.
use crate::autograd::{VjpRule, graph::SavedTensor};
use crate::cpu_backend::index::IndexElement;
use crate::{CpuStorageRef, Error, Layout, Result, Shape, Tensor};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub(crate) enum IndexRule {
    Empty(Shape),
    Read(Box<Layout>),
    IndexedAdd {
        indexes: Option<Arc<SavedTensor>>,
        dim: usize,
        select: bool,
    },
    Scatter {
        indexes: Arc<SavedTensor>,
        dim: usize,
        winners: Option<Arc<SavedTensor>>,
    },
    Windows {
        dim: usize,
        size: usize,
        step: usize,
    },
    View(Box<Selection>),
    Gather {
        input: Shape,
        indexes: Arc<SavedTensor>,
        dim: usize,
    },
    Unfold {
        dim: usize,
        output_size: usize,
        step: usize,
    },
}

#[derive(Clone, Debug)]
pub(crate) struct Selection {
    input: Shape,
    positions: Layout,
    reverse: Vec<usize>,
}

impl IndexRule {
    pub(in crate::autograd) fn push(
        &self,
        position: usize,
        d: &Tensor,
        shape: &Shape,
    ) -> Result<Tensor> {
        // Scatter copies its base into the output. Broadcast a single zero
        // so a source-only tangent needs no extra dense destination.
        let zeros = || Tensor::zeros((), d.dtype(), d.device())?.broadcast_as(shape);
        let value = match self {
            Self::Empty(_) => zeros()?,
            Self::View(plan) => {
                let selected = d.read_selection(&plan.positions)?;
                if plan.reverse.is_empty() {
                    selected
                } else {
                    selected.flip(&plan.reverse)?
                }
            }
            // Read is the adjoint recorded by View's pullback.
            Self::Read(layout) => Self::fold_selection(d, layout, shape)?,
            Self::Gather { indexes, dim, .. } => {
                let ids = Tensor::from_saved(indexes)?;
                if ids.rank() == 1 && d.rank() > 1 {
                    d.index_select(&ids, *dim)?
                } else {
                    d.gather(&ids, *dim)?
                }
            }
            Self::IndexedAdd {
                indexes,
                dim,
                select,
            } => {
                if position == 0 {
                    return Ok(d.clone());
                }
                let ids =
                    Tensor::from_saved(indexes.as_deref().expect("tracked source needs indexes"))?;
                if *select {
                    zeros()?.index_add(&ids, d, *dim)?
                } else {
                    // Includes gather's adjoint, which can cover a prefix
                    // of the destination along every non-index axis.
                    zeros()?.scatter_add_gather(&ids, d, *dim)?
                }
            }
            Self::Scatter { indexes, dim, .. } => {
                if position == 0 {
                    // Clearing the written positions is self-adjoint.
                    self.apply(position, d)?
                } else {
                    zeros()?.scatter(&Tensor::from_saved(indexes)?, d, *dim)?
                }
            }
            Self::Unfold { dim, step, .. } => {
                d.unfold(*dim, shape.dims()[shape.rank() - 1], *step)?
            }
            Self::Windows { dim, step, .. } => d.fold(*dim, shape.dims()[*dim], *step)?,
        };
        Ok(value)
    }

    fn fold_selection(source: &Tensor, positions: &Layout, shape: &Shape) -> Result<Tensor> {
        crate::cpu_backend::spatial::fold(source, positions, shape.dims())?
            .record_index(source, || Ok(Self::Read(Box::new(positions.clone()))))
    }

    pub(crate) fn apply(&self, position: usize, grad: &Tensor) -> Result<Tensor> {
        match self {
            Self::Read(layout) => grad.read_selection(layout),
            Self::IndexedAdd {
                indexes,
                dim,
                select,
            } => {
                if position == 0 {
                    return Ok(grad.clone());
                }
                let indexes =
                    Tensor::from_saved(indexes.as_deref().expect("source gradient needs indexes"))?;
                if *select {
                    grad.index_select(&indexes, *dim)
                } else {
                    grad.gather(&indexes, *dim)
                }
            }
            Self::Scatter {
                indexes,
                dim,
                winners,
            } => {
                let indexes = Tensor::from_saved(indexes)?;
                let zero = || Tensor::zeros((), grad.dtype(), grad.device());
                if position == 0 {
                    return grad.scatter(&indexes, &zero()?.broadcast_as(indexes.shape())?, *dim);
                }
                let contribution = grad.gather(&indexes, *dim)?;
                if let Some(mask) = winners {
                    // Selection discards NaN/Inf cotangents for overwritten
                    // sources. Multiplication by zero would leak them.
                    Tensor::from_saved(mask)?.where_cond(&contribution, &zero()?)
                } else {
                    Ok(contribution)
                }
            }
            Self::Windows { dim, size, step } => grad.unfold(*dim, *size, *step),
            Self::Empty(input) => Tensor::zeros(input, grad.dtype(), grad.device()),
            Self::View(plan) => {
                let flipped;
                let source = if plan.reverse.is_empty() {
                    grad
                } else {
                    flipped = grad.flip(&plan.reverse)?;
                    &flipped
                };
                // This kernel accumulates source values at arbitrary strided offsets.
                Self::fold_selection(source, &plan.positions, &plan.input)
            }
            Self::Gather {
                input,
                indexes,
                dim,
            } => {
                let zeros = Tensor::zeros(input, grad.dtype(), grad.device())?;
                let indexes = Tensor::from_saved(indexes)?;
                // index_select uses the same index vector for every outer
                // coordinate. Broadcast the vector without copying its data.
                let indexes = if indexes.rank() == 1 && input.rank() > 1 {
                    let mut dims = vec![1; input.rank()];
                    dims[*dim] = indexes.dims()[0];
                    indexes.view(dims)?.broadcast_as(grad.shape())?
                } else {
                    indexes
                };
                zeros.scatter_add_gather(&indexes, grad, *dim)
            }
            Self::Unfold {
                dim,
                output_size,
                step,
            } => {
                let mut dims = grad.dims()[..grad.rank() - 1].to_vec();
                dims[*dim] = *output_size;
                let windows = Layout::contiguous(dims.as_slice()).unfold(
                    *dim,
                    grad.dims()[grad.rank() - 1],
                    *step,
                )?;
                crate::cpu_backend::spatial::fold(grad, &windows, &dims)?.record_index(grad, || {
                    Ok(Self::Windows {
                        dim: *dim,
                        size: grad.dims()[grad.rank() - 1],
                        step: *step,
                    })
                })
            }
        }
    }
}

impl Tensor {
    #[inline]
    pub(crate) fn record_index(
        self,
        input: &Self,
        rule: impl FnOnce() -> Result<IndexRule>,
    ) -> Result<Self> {
        self.record_with_output([input], |output| {
            // Empty selections need neither saved index allocations nor
            // arithmetic on possibly unrepresentable inactive strides.
            let rule = if output.elem_count() == 0 {
                IndexRule::Empty(input.shape().clone())
            } else {
                rule()?
            };
            Ok(VjpRule::Index(rule))
        })
    }

    // Build a second plan only when recording, against the original logical
    // shape. This lets us release the input allocation immediately.
    #[inline]
    pub(crate) fn record_selection(
        self,
        input: &Self,
        plan: impl FnOnce(&Layout) -> Result<(Layout, Vec<usize>)>,
    ) -> Result<Self> {
        self.record_index(input, || {
            let (positions, reverse) = plan(&Layout::contiguous(input.shape()))?;
            Ok(IndexRule::View(Box::new(Selection {
                input: input.shape().clone(),
                positions,
                reverse,
            })))
        })
    }

    #[inline]
    pub(crate) fn record_indexed_add(
        self,
        base: &Self,
        indexes: &Self,
        source: &Self,
        dim: usize,
        select: bool,
    ) -> Result<Self> {
        self.record([base, source], || {
            let op = if select { "index_add" } else { "scatter_add" };
            Ok(VjpRule::Index(IndexRule::IndexedAdd {
                indexes: source
                    .requires_grad()
                    .then(|| indexes.save_value(op))
                    .transpose()?,
                dim,
                select,
            }))
        })
    }

    #[inline]
    pub(crate) fn record_scatter(
        self,
        base: &Self,
        indexes: &Self,
        source: &Self,
        dim: usize,
    ) -> Result<Self> {
        self.record([base, source], || {
            let saved = indexes.save_value("scatter")?;
            let winners =
                if source.requires_grad() && indexes.elem_count() != 0 && indexes.dims()[dim] > 1 {
                    last_writers(indexes, dim, base.dims()[dim])?
                } else {
                    None
                };
            Ok(VjpRule::Index(IndexRule::Scatter {
                indexes: saved,
                dim,
                winners,
            }))
        })
    }
}

// Only positions in the same lane can collide. Swapping the scatter
// dimension to the end preserves their relative forward write order.
fn last_writers(indexes: &Tensor, dim: usize, size: usize) -> Result<Option<Arc<SavedTensor>>> {
    let last = indexes.rank() - 1;
    let layout = indexes.layout().transpose(dim, last)?;
    let mut unique = true;
    let mask = indexes.with_cpu_storage_inner(|data, _| {
        Tensor::from_exact_writer(layout.shape(), indexes.device(), |out| {
            match data {
                CpuStorageRef::U8(ids) => mark(ids, &layout, size, out),
                CpuStorageRef::U32(ids) => mark(ids, &layout, size, out),
                CpuStorageRef::I16(ids) => mark(ids, &layout, size, out),
                CpuStorageRef::I32(ids) => mark(ids, &layout, size, out),
                CpuStorageRef::I64(ids) => mark(ids, &layout, size, out),
                _ => Err(Error::UnsupportedDTypeForOp {
                    op: "scatter",
                    dtype: data.dtype(),
                }),
            }
            .map(|all| unique = all)
        })
    })?;
    if unique {
        Ok(None)
    } else {
        Ok(Some(mask.transpose(dim, last)?.save_value("scatter")?))
    }
}

fn mark<I: IndexElement>(
    ids: &[I],
    layout: &Layout,
    size: usize,
    out: &mut crate::ExactOutput<u8>,
) -> Result<bool> {
    let axis = layout.dims().len() - 1;
    let width = layout.dims()[axis];
    let step = layout.stride()[axis];
    let mut unique = true;
    let mut writers = std::collections::HashMap::with_capacity(width.min(size));
    for base in layout.block_offsets(axis) {
        writers.clear();
        let index = |i: usize| ids[base + i * step].to_index("scatter");
        for i in 0..width {
            writers.insert(index(i)?, i);
        }
        if writers.len() == width {
            out.extend_repeated(1, width)?;
        } else {
            unique = false;
            for i in 0..width {
                out.write_next(u8::from(writers[&index(i)?] == i))?;
            }
        }
    }
    Ok(unique)
}
