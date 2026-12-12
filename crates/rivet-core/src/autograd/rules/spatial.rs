//! Spatial pullbacks. The forward wrappers have already promoted
//! signals and unbatched inputs and converted the logical input axes to NCHW.
use super::super::{VjpRule, graph::SavedTensor};
use crate::cpu_backend::spatial as cpu;
use crate::{ConvOptions, Error, Pool2dOptions, Result, SpatialLayout, Tensor};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub(crate) struct SpatialRule(Box<SpatialOp>);

#[derive(Clone, Debug)]
enum SpatialOp {
    ConvAdjoint {
        input_grad: bool,
        factor: Option<Arc<SavedTensor>>,
        seed: Option<Arc<SavedTensor>>,
        factor_shape: [usize; 4],
        options: ConvOptions<2>,
        transpose: bool,
    },
    PoolAdjoint {
        output: [usize; 2],
        options: Option<Pool2dOptions>,
        include_pad: bool,
        maxima: Option<Arc<SavedTensor>>,
    },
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

    // The two partial adjoints form a closed pair under differentiation
    // with respect to their factors. Their seeds always use canonical axes.
    fn conv_adjoint(
        g: &Tensor,
        other: &Tensor,
        target: [usize; 4],
        options: ConvOptions<2>,
        transpose: bool,
        input_grad: bool,
    ) -> Result<Tensor> {
        let result = if input_grad {
            cpu::conv_input_grad(g, other, target, options, transpose)?
        } else {
            cpu::conv_weight_grad(g, other, target, options, transpose)?
        };
        result.record([g, other], || {
            let op = SpatialOp::ConvAdjoint {
                input_grad,
                factor: g
                    .requires_grad()
                    .then(|| other.save_value("conv_backward"))
                    .transpose()?,
                seed: other
                    .requires_grad()
                    .then(|| g.save_value("conv_backward"))
                    .transpose()?,
                factor_shape: other
                    .dims()
                    .try_into()
                    .expect("canonical convolution factor"),
                options: ConvOptions {
                    layout: SpatialLayout::ChannelsFirst,
                    ..options
                },
                transpose,
            };
            Ok(VjpRule::Spatial(Self(Box::new(op))))
        })
    }

    pub(super) fn apply(
        &self,
        position: usize,
        grad: &Tensor,
        ctx: &super::Context<'_>,
    ) -> Result<Tensor> {
        let layout = match self.0.as_ref() {
            SpatialOp::ConvAdjoint {
                input_grad,
                factor,
                seed,
                factor_shape,
                options,
                transpose,
            } => {
                // For B(x,w), the VJP of B_x* (g,w) in g is B(h,w);
                // the w contribution is B_w* (g,h). Swap x,w for B_w*.
                return if position == 0 {
                    let other =
                        ctx.input(factor.as_deref().expect("saved convolution factor"), 1)?;
                    let (x, w) = if *input_grad {
                        (grad, &other)
                    } else {
                        (&other, grad)
                    };
                    if *transpose {
                        x.conv_transpose2d(w, None, *options)
                    } else {
                        x.conv2d(w, None, *options)
                    }
                } else {
                    let g = ctx.input(seed.as_deref().expect("saved convolution seed"), 0)?;
                    Self::conv_adjoint(&g, grad, *factor_shape, *options, *transpose, !*input_grad)
                };
            }
            SpatialOp::PoolAdjoint {
                output,
                options,
                include_pad,
                maxima,
            } => {
                return if let Some(saved) = maxima {
                    // Gather using the primal's fixed winners, never the maxima
                    // of the incoming direction. Its transpose scatters again.
                    cpu::pool_selected(&Tensor::from_saved(saved)?, grad, *output, *options)?
                        .record([grad], || {
                            Ok(VjpRule::Spatial(Self(Box::new(SpatialOp::Pool {
                                input_shape: grad.dims().try_into().expect("canonical image"),
                                layout: SpatialLayout::ChannelsFirst,
                                options: *options,
                                include_pad: *include_pad,
                                maxima: maxima.clone(),
                            }))))
                        })
                } else if let Some(opts) = options {
                    grad.avg_pool2d(*opts, *include_pad)
                } else {
                    grad.adaptive_avg_pool2d(*output, SpatialLayout::ChannelsFirst)
                };
            }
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
                if position == 2 {
                    return g.sum_dims(&[0, 2, 3], false);
                }
                let input_grad = position == 0;
                let saved = if input_grad { weight } else { input };
                let other = ctx.input(
                    saved.as_deref().ok_or(Error::InvalidArgument {
                        op: "conv_backward",
                        reason: "missing saved operand",
                    })?,
                    1 - position,
                )?;
                let target = if input_grad {
                    input_shape
                } else {
                    weight_shape
                };
                Self::conv_adjoint(g, &other, *target, *options, *transpose, input_grad)
            }
            SpatialOp::ConvAdjoint { .. } | SpatialOp::PoolAdjoint { .. } => unreachable!(),
            SpatialOp::Pool {
                input_shape,
                options,
                include_pad,
                maxima,
                ..
            } => {
                let x = maxima.as_deref().map(Tensor::from_saved).transpose()?;
                cpu::pool_grad(g, *input_shape, *options, *include_pad, x.as_ref())?.record(
                    [g],
                    || {
                        let op = SpatialOp::PoolAdjoint {
                            output: [g.dims()[2], g.dims()[3]],
                            options: options.map(|opts| Pool2dOptions {
                                layout: SpatialLayout::ChannelsFirst,
                                ..opts
                            }),
                            include_pad: *include_pad,
                            maxima: maxima.clone(),
                        };
                        Ok(VjpRule::Spatial(Self(Box::new(op))))
                    },
                )
            }
        }
    }
}

impl SpatialRule {
    pub(in crate::autograd) fn inspection(&self) -> (&'static str, usize) {
        use crate::autograd::inspection::saved_bytes;

        match self.0.as_ref() {
            SpatialOp::Conv {
                input,
                weight,
                transpose,
                ..
            } => (
                if *transpose {
                    "conv_transpose2d"
                } else {
                    "conv2d"
                },
                saved_bytes([input.as_deref(), weight.as_deref()]),
            ),
            SpatialOp::ConvAdjoint { factor, seed, .. } => (
                "convolution_backward",
                saved_bytes([factor.as_deref(), seed.as_deref()]),
            ),
            SpatialOp::Pool {
                options, maxima, ..
            }
            | SpatialOp::PoolAdjoint {
                options, maxima, ..
            } => {
                let name = match (options.is_some(), maxima.is_some()) {
                    (true, true) => "max_pool2d",
                    (true, false) => "avg_pool2d",
                    (false, true) => "adaptive_max_pool2d",
                    (false, false) => "adaptive_avg_pool2d",
                };
                (name, saved_bytes([maxima.as_deref()]))
            }
        }
    }
}
