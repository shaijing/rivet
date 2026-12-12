//! First-order spatial pullbacks. The forward wrappers have already promoted
//! signals and unbatched inputs and converted the logical input axes to NCHW.
use super::super::graph::SavedTensor;
use crate::cpu_backend::spatial as cpu;
use crate::{ConvOptions, Error, Pool2dOptions, Result, SpatialLayout, Tensor};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub(crate) struct SpatialRule(Box<SpatialOp>);

#[derive(Clone, Debug)]
enum SpatialOp {
    Conv {
        input_shape: [usize; 4],
        weight_shape: [usize; 4],
        input: Option<Arc<SavedTensor>>,
        weight: Option<Arc<SavedTensor>>,
        options: ConvOptions<2>,
        transpose: bool,
    },
    Pool {
        input_shape: [usize; 4],
        layout: SpatialLayout,
        options: Option<Pool2dOptions>,
        include_pad: bool,
        maxima: Option<Arc<SavedTensor>>,
    },
}

impl SpatialRule {
    pub(crate) fn conv(
        x: &Tensor,
        weight: &Tensor,
        options: ConvOptions<2>,
        transpose: bool,
    ) -> Result<Self> {
        let op = if transpose {
            "conv_transpose2d"
        } else {
            "conv2d"
        };
        Ok(Self(Box::new(SpatialOp::Conv {
            input_shape: x.dims().try_into().expect("validated input"),
            weight_shape: weight.dims().try_into().expect("validated weights"),
            input: weight
                .requires_grad()
                .then(|| x.save_value(op))
                .transpose()?,
            weight: x
                .requires_grad()
                .then(|| weight.save_value(op))
                .transpose()?,
            options,
            transpose,
        })))
    }

    pub(crate) fn pool(
        x: &Tensor,
        layout: SpatialLayout,
        options: Option<Pool2dOptions>,
        average: Option<bool>,
    ) -> Result<Self> {
        let op = if options.is_some() {
            "max_pool2d"
        } else {
            "adaptive_max_pool2d"
        };
        Ok(Self(Box::new(SpatialOp::Pool {
            input_shape: x.dims().try_into().expect("validated input"),
            layout,
            options,
            include_pad: average.unwrap_or(false),
            maxima: average.is_none().then(|| x.save_value(op)).transpose()?,
        })))
    }

    pub(crate) fn apply(&self, position: usize, grad: &Tensor) -> Result<Tensor> {
        let layout = match self.0.as_ref() {
            SpatialOp::Conv { options, .. } => options.layout,
            SpatialOp::Pool { layout, .. } => *layout,
        };
        // The output has the user's channel order. Reinterpret the seed as
        // NCHW before the kernels. Earlier view nodes undo the input mapping.
        let canonical;
        let g = match layout {
            SpatialLayout::ChannelsFirst => grad,
            SpatialLayout::ChannelsLast => {
                canonical = grad.permute(&[0, 3, 1, 2])?;
                &canonical
            }
        };
        match self.0.as_ref() {
            SpatialOp::Conv {
                input_shape,
                weight_shape,
                input,
                weight,
                options,
                transpose,
            } => {
                let saved = |s: &Option<Arc<SavedTensor>>| {
                    Tensor::from_saved(s.as_deref().ok_or(Error::InvalidArgument {
                        op: "conv_backward",
                        reason: "missing saved operand",
                    })?)
                };
                match position {
                    0 => {
                        cpu::conv_input_grad(g, &saved(weight)?, *input_shape, *options, *transpose)
                    }
                    1 => cpu::conv_weight_grad(
                        g,
                        &saved(input)?,
                        *weight_shape,
                        *options,
                        *transpose,
                    ),
                    2 => g.sum_dims(&[0, 2, 3], false),
                    _ => unreachable!("convolution has at most three inputs"),
                }
            }
            SpatialOp::Pool {
                input_shape,
                options,
                include_pad,
                maxima,
                ..
            } => {
                let x = maxima.as_deref().map(Tensor::from_saved).transpose()?;
                cpu::pool_grad(g, *input_shape, *options, *include_pad, x.as_ref())
            }
        }
    }
}
