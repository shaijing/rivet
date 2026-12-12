//! On a fixed interpolation cell, <seed, sample(image, grid)> is linear
//! in the image and seed and bilinear in the two coordinate components.
//! Each transpose fills the previous free slot and frees another one.
use super::Context;
use crate::autograd::{VjpRule, graph::SavedTensor};
use crate::cpu_backend::spatial::{self, grid_grad};
use crate::{GridSampleOptions, ResizeMode, Result, SpatialLayout, Tensor};
use std::sync::Arc;

const IMAGE: usize = 0;
const GRID: usize = 1;
const SEED: usize = 2;
const FIRST: usize = 3;
const SECOND: usize = 4;

#[derive(Clone, Debug)]
pub(crate) struct GridRule(Box<Sampling>);

#[derive(Clone, Debug)]
struct Sampling {
    shape: [usize; 4],
    options: GridSampleOptions,
    output: usize,
    operands: [Option<Arc<SavedTensor>>; 5],
}

impl GridRule {
    pub(crate) fn new(x: &Tensor, grid: &Tensor, options: GridSampleOptions) -> Result<Self> {
        let image = (grid.requires_grad() && options.mode != ResizeMode::Nearest)
            .then(|| x.save_value("grid_sample_2d"))
            .transpose()?;
        Ok(Self(Box::new(Sampling {
            shape: x.dims().try_into().expect("canonical image"),
            options,
            output: SEED,
            operands: [
                image,
                Some(grid.save_value("grid_sample_2d")?),
                None,
                None,
                None,
            ],
        })))
    }

    pub(super) fn apply(
        &self,
        position: usize,
        grad: &Tensor,
        ctx: &Context<'_>,
    ) -> Result<Tensor> {
        let plan = &self.0;
        let opts = GridSampleOptions {
            layout: SpatialLayout::ChannelsFirst,
            ..plan.options
        };
        let mut args: [Option<Tensor>; 5] = Default::default();
        for (i, saved) in plan.operands.iter().enumerate() {
            if let Some(value) = saved
                && (i != position || i == GRID)
            {
                args[i] = Some(ctx.input(value, i)?);
            }
        }
        args[plan.output] = Some(if plan.options.layout == SpatialLayout::ChannelsLast {
            grad.permute(&[0, 3, 1, 2])?
        } else {
            grad.clone()
        });
        let [image, grid, seed, u, v] = args.each_ref().map(Option::as_ref);
        let grid = grid.expect("sampling grid");
        let output = if position == GRID {
            // No third coordinate partial exists inside a bilinear cell.
            if opts.mode == ResizeMode::Nearest || v.is_some() && u.is_some() {
                return grid.zeros_like();
            }
            if u.is_none() { FIRST } else { SECOND }
        } else {
            position
        };
        let value = match output {
            IMAGE => grid_grad::input(
                seed.expect("image or coordinate adjoint requires seed"),
                grid,
                plan.shape,
                opts,
                u,
                v,
            ),
            SEED => match u {
                Some(d) => grid_grad::tangent(
                    image.expect("seed or coordinate adjoint requires image"),
                    grid,
                    d,
                    v,
                    opts,
                ),
                None => spatial::grid(
                    image.expect("seed or coordinate adjoint requires image"),
                    grid,
                    opts,
                ),
            },
            FIRST | SECOND => grid_grad::coordinates(
                seed.expect("image or coordinate adjoint requires seed"),
                image.expect("seed or coordinate adjoint requires image"),
                grid,
                opts,
                u.or(v),
            ),
            _ => unreachable!(),
        }?;
        value.record_optional(args.each_ref().map(Option::as_ref), || {
            let mut operands = plan.operands.clone();
            operands[output] = None;
            operands[plan.output] = Some(
                args[plan.output]
                    .as_ref()
                    .expect("incoming cotangent")
                    .save_value("grid_sample_backward")?,
            );
            Ok(VjpRule::Grid(Self(Box::new(Sampling {
                shape: plan.shape,
                options: opts,
                output,
                operands,
            }))))
        })
    }

    pub(in crate::autograd) fn inspection(&self) -> (&'static str, usize) {
        (
            "grid_sample_2d",
            crate::autograd::inspection::saved_bytes(
                self.0.operands.each_ref().map(Option::as_deref),
            ),
        )
    }
}
