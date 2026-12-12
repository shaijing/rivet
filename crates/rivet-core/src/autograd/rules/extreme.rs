//! Selection is fixed in the pullback. Only the cotangent remains differentiable.
use crate::autograd::{VjpRule, graph::SavedTensor};
use crate::{Result, Shape, Tensor};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub(crate) enum ExtremeRule {
    Reduce(Box<Group>),
    Pair {
        left: Arc<SavedTensor>,
        right: Option<Arc<SavedTensor>>,
    },
}

#[derive(Clone, Debug)]
pub(crate) struct Group {
    selected: Arc<SavedTensor>,
    axes: Vec<isize>,
    kept: Shape,
}

impl ExtremeRule {
    pub(in crate::autograd) fn push(
        &self,
        position: usize,
        d: &Tensor,
        shape: &Shape,
    ) -> Result<Tensor> {
        let Self::Reduce(group) = self else {
            return self.apply(position, d);
        };
        let mask = Tensor::from_saved(&group.selected)?;
        let counts = mask.to_dtype(d.dtype())?.sum_dims(&group.axes, true)?;
        let zero = Tensor::zeros((), d.dtype(), d.device())?;
        mask.where_cond(d, &zero)?
            .broadcast_div(&counts)?
            .sum_dims(&group.axes, true)?
            .reshape(shape)
    }

    pub(crate) fn apply(&self, position: usize, grad: &Tensor) -> Result<Tensor> {
        let zero = Tensor::zeros((), grad.dtype(), grad.device())?;
        match self {
            Self::Reduce(group) => {
                let selected = Tensor::from_saved(&group.selected)?;
                let counts = selected
                    .to_dtype(grad.dtype())?
                    .sum_dims(&group.axes, true)?;
                let share = grad.reshape(&group.kept)?.div(&counts)?;
                selected.where_cond(&share, &zero)
            }
            Self::Pair { left, right } => {
                let left = Tensor::from_saved(left)?;
                let Some(right) = right else {
                    // Clamp takes the input on equality, even for a tensor bound.
                    return if position == 0 {
                        left.where_cond(grad, &zero)
                    } else {
                        left.where_cond(&zero, grad)
                    };
                };
                let right = Tensor::from_saved(right)?;
                let (own, other) = if position == 0 {
                    (left, right)
                } else {
                    (right, left)
                };
                let share = other.where_cond(&grad.affine(0.5, 0.)?, grad)?;
                own.where_cond(&share, &zero)
            }
        }
    }
}

impl Tensor {
    pub(crate) fn record_extreme(self, x: &Tensor, axes: &[usize]) -> Result<Self> {
        self.record_with_output([x], |out| {
            let mut dims = x.dims().to_vec();
            for &axis in axes {
                dims[axis] = 1;
            }
            let kept = Shape::from(dims);
            // Exact equality including matching NaNs and both signs of zero.
            let selected = x.is_close(&out.reshape(&kept)?, 0., 0., true)?;
            Ok(VjpRule::Extreme(ExtremeRule::Reduce(Box::new(Group {
                selected: selected.save_value("extreme_reduction")?,
                axes: axes.iter().map(|&a| a as isize).collect(),
                kept,
            }))))
        })
    }

    pub(crate) fn record_pair(self, lhs: &Self, rhs: &Self, split: bool) -> Result<Self> {
        self.record_with_output([lhs, rhs], |out| {
            let selected = |x: &Self| x.is_close(out, 0., 0., true)?.save_value("extreme");
            Ok(VjpRule::Extreme(ExtremeRule::Pair {
                left: selected(lhs)?,
                right: split.then(|| selected(rhs)).transpose()?,
            }))
        })
    }
}

impl Group {
    pub(in crate::autograd) fn inspection(&self) -> (&'static str, usize) {
        use crate::autograd::inspection::saved_bytes;

        ("extreme_reduction", saved_bytes([Some(&self.selected)]))
    }
}
