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
        let result = if g.device().is_cuda() {
            #[cfg(feature = "nvidia-cuda")]
            {
                crate::tensor::spatial_cuda::convolution_adjoint(
                    g, other, target, options, transpose, input_grad,
                )?
            }
            #[cfg(not(feature = "nvidia-cuda"))]
            unreachable!("CUDA device without CUDA support")
        } else if input_grad {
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

    pub(in crate::autograd) fn push(
        &self,
        node: &crate::autograd::graph::Node,
        position: usize,
        d: &Tensor,
        shape: &crate::Shape,
    ) -> Result<Tensor> {
        let ctx = super::Context(node, d.requires_grad());
        let value = match self.0.as_ref() {
            SpatialOp::Conv {
                input,
                weight,
                options,
                transpose,
                ..
            } => {
                if position == 2 {
                    let bias = match options.layout {
                        SpatialLayout::ChannelsFirst => d.reshape([1, d.elem_count(), 1, 1])?,
                        SpatialLayout::ChannelsLast => d.clone(),
                    };
                    return bias.broadcast_as(shape);
                }
                // Forward wrappers already canonicalized the signal, so
                // pass it directly to the kernel and keep its output layout.
                let saved = if position == 0 { weight } else { input };
                let other =
                    ctx.input(saved.as_deref().expect("convolution factor"), 1 - position)?;
                let (x, w) = if position == 0 {
                    (d, &other)
                } else {
                    (&other, d)
                };
                if x.device().is_cuda() {
                    let canonical = ConvOptions {
                        layout: SpatialLayout::ChannelsFirst,
                        ..*options
                    };
                    let result = if *transpose {
                        x.conv_transpose2d(w, None, canonical)?
                    } else {
                        x.conv2d(w, None, canonical)?
                    };
                    if options.layout == SpatialLayout::ChannelsLast {
                        result.permute(&[0, 2, 3, 1])?.contiguous()?
                    } else {
                        result
                    }
                } else {
                    cpu::conv(x, w, None, *options, *transpose)?.record([x, w], || {
                        Ok(VjpRule::Spatial(Self::conv(x, w, *options, *transpose)?))
                    })?
                }
            }
            SpatialOp::ConvAdjoint {
                input_grad,
                factor,
                seed,
                options,
                transpose,
                ..
            } => {
                let saved = if position == 0 { factor } else { seed };
                let other = ctx.input(saved.as_deref().expect("adjoint factor"), 1 - position)?;
                let (g, x) = if position == 0 {
                    (d, &other)
                } else {
                    (&other, d)
                };
                Self::conv_adjoint(
                    g,
                    x,
                    shape
                        .dims()
                        .try_into()
                        .expect("canonical convolution target"),
                    *options,
                    *transpose,
                    *input_grad,
                )?
            }
            SpatialOp::Pool {
                layout,
                options,
                include_pad,
                maxima,
                ..
            } => {
                let dims = shape.dims();
                let output = match layout {
                    SpatialLayout::ChannelsFirst => [dims[2], dims[3]],
                    SpatialLayout::ChannelsLast => [dims[1], dims[2]],
                };
                let opts = options.map(|o| Pool2dOptions {
                    layout: SpatialLayout::ChannelsFirst,
                    ..o
                });
                let value = Self::pool_direction(d, output, opts, *include_pad, maxima)?;
                match layout {
                    SpatialLayout::ChannelsFirst => value,
                    SpatialLayout::ChannelsLast => value.permute(&[0, 2, 3, 1])?,
                }
            }
            SpatialOp::PoolAdjoint {
                options,
                include_pad,
                maxima,
                ..
            } => {
                let x = maxima.as_deref().map(Tensor::from_saved).transpose()?;
                cpu::pool_grad(
                    d,
                    shape.dims().try_into().expect("canonical pool target"),
                    *options,
                    *include_pad,
                    x.as_ref(),
                )?
                .record([d], || Ok(VjpRule::Spatial(self.clone())))?
            }
        };
        Ok(value)
    }

    // The JVP and the transpose of the pullback use the same linear map.
    // The primal selects the winners, even if the direction ranks them differently.
    fn pool_direction(
        d: &Tensor,
        output: [usize; 2],
        options: Option<Pool2dOptions>,
        include_pad: bool,
        maxima: &Option<Arc<SavedTensor>>,
    ) -> Result<Tensor> {
        if let Some(saved) = maxima {
            cpu::pool_selected(&Tensor::from_saved(saved)?, d, output, options)?.record([d], || {
                Ok(VjpRule::Spatial(Self(Box::new(SpatialOp::Pool {
                    input_shape: d.dims().try_into().expect("canonical image"),
                    layout: SpatialLayout::ChannelsFirst,
                    options,
                    include_pad,
                    maxima: maxima.clone(),
                }))))
            })
        } else if let Some(opts) = options {
            d.avg_pool2d(opts, include_pad)
        } else {
            d.adaptive_avg_pool2d(output, SpatialLayout::ChannelsFirst)
        }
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
                return Self::pool_direction(grad, *output, *options, *include_pad, maxima);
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
