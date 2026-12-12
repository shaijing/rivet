//! Interpolation and patch folding are linear in the data. Retain geometry
//! alone and apply the original map when differentiating the adjoint.
use crate::autograd::VjpRule;
use crate::cpu_backend::spatial as cpu;
use crate::{ConvOptions, ResizeOptions, Result, SpatialLayout, Tensor};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub(crate) enum InterpolationRule {
    Resize {
        input: [usize; 2],
        options: ResizeOptions,
    },
    ResizeAdjoint {
        output: [usize; 2],
        options: ResizeOptions,
    },
    Fold(Arc<Windows>),
    Columns(Arc<Windows>),
}

#[derive(Debug)]
pub(crate) struct Windows {
    output: [usize; 2],
    kernel: [usize; 2],
    options: ConvOptions<2>,
}

fn canonical(grad: &Tensor, layout: SpatialLayout) -> Result<Tensor> {
    match layout {
        SpatialLayout::ChannelsFirst => Ok(grad.clone()),
        SpatialLayout::ChannelsLast => grad.permute(&[0, 3, 1, 2]),
    }
}

impl InterpolationRule {
    pub(crate) fn fold(output: [usize; 2], kernel: [usize; 2], options: ConvOptions<2>) -> Self {
        Self::Fold(Arc::new(Windows {
            output,
            kernel,
            options,
        }))
    }

    pub(crate) fn apply(&self, grad: &Tensor) -> Result<Tensor> {
        match self {
            Self::Resize { input, options } => {
                let g = canonical(grad, options.layout)?;
                cpu::resize_grad(&g, *input, *options)?.record([&g], || {
                    Ok(VjpRule::Interpolation(Self::ResizeAdjoint {
                        output: [g.dims()[2], g.dims()[3]],
                        options: ResizeOptions {
                            layout: SpatialLayout::ChannelsFirst,
                            ..*options
                        },
                    }))
                })
            }
            Self::ResizeAdjoint { output, options } => cpu::resize(grad, *output, *options),
            Self::Fold(plan) => {
                let g = canonical(grad, plan.options.layout)?;
                cpu::unfold_image(&g, plan.kernel, plan.options)?.record([&g], || {
                    Ok(VjpRule::Interpolation(Self::Columns(plan.clone())))
                })
            }
            Self::Columns(plan) => cpu::fold_image(
                grad,
                plan.output,
                plan.kernel,
                ConvOptions {
                    layout: SpatialLayout::ChannelsFirst,
                    ..plan.options
                },
            ),
        }
    }
}
