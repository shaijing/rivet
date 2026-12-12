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
    Cumsum(usize),
    Flip(Vec<usize>),
    Stack(usize),
    EmptyProduct(Box<[Shape; 2]>),
    Cat(usize, Box<[(usize, usize)]>),
    Diag(isize),
    Triangle(isize, bool),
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
    pub(crate) fn apply(&self, position: usize, grad: &Tensor) -> Result<Tensor> {
        match self {
            Self::Reshape(input) => grad.reshape(input),
            Self::Transpose(a, b) => grad.transpose(*a, *b),
            Self::Permute(inverse) => grad.permute(inverse),
            Self::Cumsum(dim) => grad.flip(&[*dim])?.cumsum(*dim)?.flip(&[*dim]),
            Self::Flip(dims) => grad.flip(dims),
            Self::EmptyProduct(inputs) => {
                Tensor::zeros(&inputs[position], grad.dtype(), grad.device())
            }
            Self::Stack(dim) => grad.get_on_dim(*dim, position),
            Self::Cat(dim, ranges) => {
                let (start, len) = ranges[position];
                grad.narrow(*dim, start, len)
            }
            Self::Diag(offset) => grad.diagonal(*offset, 0, 1),
            Self::Triangle(offset, true) => grad.triu(*offset),
            Self::Triangle(offset, false) => grad.tril(*offset),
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
        if divisor.is_none() {
            let keep = self.rank() == input.rank();
            return self.record([input], || {
                Ok(VjpRule::Direct(crate::autograd::TapeFragment::sum(
                    input.shape(),
                    axes,
                    keep,
                )))
            });
        }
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

impl Reduction {
    pub(crate) fn push(&self, direction: &Tensor, output: &Shape) -> Result<Tensor> {
        if output.rank() == 0 {
            return if self.divisor.is_some() {
                direction.mean_all()
            } else {
                direction.sum_all()
            };
        }
        let (axes, keep) = self.axes(output);
        let axes = axes.into_iter().map(|i| i as isize).collect::<Vec<_>>();
        if self.divisor.is_some() {
            direction.mean_dims(&axes, keep)
        } else {
            direction.sum_dims(&axes, keep)
        }
    }
}

impl Reduction {
    pub(in crate::autograd) fn inspection(&self) -> (&'static str, usize) {
        (
            if self.divisor.is_some() {
                "mean"
            } else {
                "sum"
            },
            0,
        )
    }
}

impl Reduction {
    pub(in crate::autograd) fn primitive(&self, output: &Shape) -> crate::autograd::Primitive {
        let (axes, keep) = self.axes(output);
        if self.divisor.is_some() {
            crate::autograd::Primitive::Mean(axes, keep)
        } else {
            crate::autograd::Primitive::Sum(axes, keep)
        }
    }

    fn axes(&self, output: &Shape) -> (Vec<usize>, bool) {
        let keep = output.rank() == self.input.rank();
        let axes = if output.rank() == 0 {
            (0..self.input.rank()).collect()
        } else if keep {
            self.input
                .dims()
                .iter()
                .zip(output.dims())
                .enumerate()
                .filter_map(|(i, (a, b))| (a != b).then_some(i))
                .collect()
        } else {
            self.removed.clone()
        };
        (axes, keep)
    }
}
