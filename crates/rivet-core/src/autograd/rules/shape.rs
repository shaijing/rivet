//! Layout and reduction pullbacks use logical shapes, independent of how
//! the forward operation materialized its output.
use crate::autograd::VjpRule;
use crate::{DType, Device, Error, Result, Shape, Tensor};

#[derive(Clone, Debug)]
pub(crate) enum ShapeRule {
    Reshape(Shape),
    Transpose(usize, usize),
    Permute(Vec<usize>),
    Copy(Device),
    // Isolate reduction metadata so it does not enlarge every graph node.
    Reduce(Box<Reduction>),
}

#[derive(Clone, Debug)]
pub(crate) struct Reduction {
    input: Shape,
    // A scalar seed already broadcasts without any inserted dimensions.
    removed: Vec<usize>,
    divisor: Option<usize>,
}

impl ShapeRule {
    pub(crate) fn apply(&self, _position: usize, grad: &Tensor) -> Result<Tensor> {
        match self {
            Self::Reshape(input) => grad.reshape(input),
            Self::Transpose(a, b) => grad.transpose(*a, *b),
            Self::Permute(inverse) => grad.permute(inverse),
            Self::Copy(source) => grad.to_device(source),
            Self::Reduce(reduction) => {
                // Scale the compact seed before broadcasting instead of
                // materializing a dense tensor in the input shape.
                let mut seed = match reduction.divisor {
                    None | Some(1) => grad.clone(),
                    Some(n) => match grad.dtype() {
                        DType::F32 => grad.div_scalar(n as f32)?,
                        DType::F64 => grad.div_scalar(n as f64)?,
                        dtype => {
                            return Err(Error::UnsupportedDTypeForOp {
                                op: "mean_backward",
                                dtype,
                            });
                        }
                    },
                };
                // The forward pass has already normalized and sorted axes.
                for &axis in &reduction.removed {
                    seed = seed.unsqueeze(axis)?;
                }
                seed.broadcast_as(&reduction.input)
            }
        }
    }
}

impl Tensor {
    #[inline]
    pub(crate) fn record_shape(
        self,
        input: &Self,
        rule: impl FnOnce() -> ShapeRule,
    ) -> Result<Self> {
        self.record([input], || Ok(VjpRule::Shape(rule())))
    }

    #[inline]
    pub(crate) fn record_reduction(
        self,
        input: &Self,
        axes: &[usize],
        divisor: Option<usize>,
    ) -> Result<Self> {
        let has_removed_axes = self.rank() != 0 && self.rank() != input.rank();
        self.record_shape(input, || {
            ShapeRule::Reduce(Box::new(Reduction {
                input: input.shape().clone(),
                removed: if has_removed_axes {
                    axes.to_vec()
                } else {
                    Vec::new()
                },
                divisor,
            }))
        })
    }
}
