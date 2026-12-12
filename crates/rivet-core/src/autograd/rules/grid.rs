//! Piecewise bilinear resampling. Record the seed and the appropriate
//! primal arguments of each pullback to differentiate it a second time.
use super::Context;
use crate::autograd::{VjpRule, graph::SavedTensor};
use crate::cpu_backend::spatial::{self, grid_grad};
use crate::{GridSampleOptions, ResizeMode, Result, SpatialLayout, Tensor};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub(crate) struct GridRule(Box<Sampling>);

#[derive(Clone, Debug)]
struct Sampling {
    shape: [usize; 4],
    input: Option<Arc<SavedTensor>>,
    grid: Arc<SavedTensor>,
    options: GridSampleOptions,
    derivative: Derivative,
}

#[derive(Clone, Debug)]
enum Derivative {
    Forward,
    Input(Option<Arc<SavedTensor>>),
    Coordinates(Option<Arc<SavedTensor>>),
}

impl GridRule {
    pub(crate) fn new(x: &Tensor, grid: &Tensor, options: GridSampleOptions) -> Result<Self> {
        Ok(Self(Box::new(Sampling {
            shape: x.dims().try_into().expect("canonical image"),
            input: (grid.requires_grad() && options.mode != ResizeMode::Nearest)
                .then(|| x.save_value("grid_sample_2d"))
                .transpose()?,
            grid: grid.save_value("grid_sample_2d")?,
            options,
            derivative: Derivative::Forward,
        })))
    }

    pub(super) fn apply(
        &self,
        position: usize,
        grad: &Tensor,
        ctx: &Context<'_>,
    ) -> Result<Tensor> {
        let s = &*self.0;
        let opts = GridSampleOptions {
            layout: SpatialLayout::ChannelsFirst,
            ..s.options
        };
        let input = || {
            s.input
                .as_deref()
                .expect("coordinate derivative needs image")
        };
        let seed = |saved: &Option<Arc<SavedTensor>>| {
            Tensor::from_saved(saved.as_deref().expect("mixed derivative needs seed"))
        };
        match &s.derivative {
            Derivative::Input(g) => {
                let grid = Tensor::from_saved(&s.grid)?;
                if position == 0 {
                    spatial::grid(grad, &grid, opts)
                } else {
                    grid_grad::coordinates(&seed(g)?, grad, &grid, opts, None)
                }
            }
            Derivative::Coordinates(g) => {
                let grid = Tensor::from_saved(&s.grid)?;
                match position {
                    0 => grid_grad::tangent(&Tensor::from_saved(input())?, &grid, grad, opts),
                    1 => grid_grad::input(&seed(g)?, &grid, s.shape, opts, Some(grad)),
                    _ => grid_grad::coordinates(
                        &seed(g)?,
                        &Tensor::from_saved(input())?,
                        &grid,
                        opts,
                        Some(grad),
                    ),
                }
            }
            Derivative::Forward => {
                // Nearest-neighbor picks are locally fixed, so neither
                // the image nor the seed is needed for a grid derivative.
                if position == 1 && opts.mode == ResizeMode::Nearest {
                    return Tensor::zeros(s.grid.layout.shape(), grad.dtype(), grad.device());
                }
                let canonical;
                let g = if s.options.layout == SpatialLayout::ChannelsLast {
                    canonical = grad.permute(&[0, 3, 1, 2])?;
                    &canonical
                } else {
                    grad
                };
                let grid = ctx.input(&s.grid, 1)?;
                if position == 0 {
                    let value = grid_grad::input(g, &grid, s.shape, opts, None)?;
                    value.record([g, &grid], || {
                        let saved = grid
                            .requires_grad()
                            .then(|| g.save_value("grid_sample_input_backward"))
                            .transpose()?;
                        Ok(VjpRule::Grid(Self(Box::new(Sampling {
                            input: None,
                            derivative: Derivative::Input(saved),
                            ..s.clone()
                        }))))
                    })
                } else {
                    let x = ctx.input(input(), 0)?;
                    let value = grid_grad::coordinates(g, &x, &grid, opts, None)?;
                    value.record([g, &x, &grid], || {
                        let saved = (grid.requires_grad() || x.requires_grad())
                            .then(|| g.save_value("grid_sample_coordinates_backward"))
                            .transpose()?;
                        Ok(VjpRule::Grid(Self(Box::new(Sampling {
                            derivative: Derivative::Coordinates(saved),
                            ..s.clone()
                        }))))
                    })
                }
            }
        }
    }
}

impl GridRule {
    pub(in crate::autograd) fn inspection(&self) -> (&'static str, usize) {
        use crate::autograd::inspection::saved_bytes;

        let seed = match &self.0.derivative {
            Derivative::Forward => None,
            Derivative::Input(seed) | Derivative::Coordinates(seed) => seed.as_deref(),
        };
        (
            "grid_sample_2d",
            saved_bytes([self.0.input.as_deref(), Some(&self.0.grid), seed]),
        )
    }
}
