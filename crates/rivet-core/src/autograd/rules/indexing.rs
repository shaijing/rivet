//! Pullbacks scatter into the immediate input's logical row-major coordinates.
//! Never use storage offsets from a sliced, broadcast or transposed parent.
use crate::autograd::{VjpRule, graph::SavedTensor};
use crate::{Layout, Result, Shape, Tensor};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub(crate) enum IndexRule {
    Empty(Shape),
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
    pub(crate) fn apply(&self, _position: usize, grad: &Tensor) -> Result<Tensor> {
        match self {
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
                crate::cpu_backend::spatial::fold(source, &plan.positions, plan.input.dims())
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
            } => grad.fold(*dim, *output_size, *step),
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
}
