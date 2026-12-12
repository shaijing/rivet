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

    // Differentiating a linear argument replaces that argument. A grid
    // direction occupies one of two symmetric slots, including the slot
    // reserved for a coordinate-valued output. A bilinear cell has no
    // higher coordinate term and nearest sampling is locally constant.
    fn slot(&self, position: usize) -> Option<usize> {
        if position != GRID {
            return Some(position);
        }
        if self.0.options.mode == ResizeMode::Nearest {
            return None;
        }
        [FIRST, SECOND]
            .into_iter()
            .find(|&i| i != self.0.output && self.0.operands[i].is_none())
    }

    pub(in crate::autograd) fn push(
        &self,
        node: &crate::autograd::graph::Node,
        position: usize,
        d: &Tensor,
        shape: &crate::Shape,
    ) -> Result<Tensor> {
        let Some(slot) = self.slot(position) else {
            return Tensor::zeros(shape, d.dtype(), d.device());
        };
        let ctx = Context(node, d.requires_grad());
        let value = self.contract(self.0.output, slot, d.clone(), &ctx)?;
        Ok(match self.0.options.layout {
            SpatialLayout::ChannelsFirst => value,
            SpatialLayout::ChannelsLast => value.permute(&[0, 2, 3, 1])?,
        })
    }

    pub(super) fn apply(
        &self,
        position: usize,
        grad: &Tensor,
        ctx: &Context<'_>,
    ) -> Result<Tensor> {
        let Some(output) = self.slot(position) else {
            return Tensor::from_saved(self.0.operands[GRID].as_deref().expect("sampling grid"))?
                .zeros_like();
        };
        let seed = match self.0.options.layout {
            SpatialLayout::ChannelsFirst => grad.clone(),
            SpatialLayout::ChannelsLast => grad.permute(&[0, 3, 1, 2])?,
        };
        self.contract(output, self.0.output, seed, ctx)
    }

    // JVP leaves the free slot unchanged. Transposition instead fills the
    // previous free slot with the incoming cotangent and frees another.
    fn contract(
        &self,
        output: usize,
        inserted: usize,
        value: Tensor,
        ctx: &Context<'_>,
    ) -> Result<Tensor> {
        let plan = &self.0;
        let opts = GridSampleOptions {
            layout: SpatialLayout::ChannelsFirst,
            ..plan.options
        };
        let mut args: [Option<Tensor>; 5] = Default::default();
        for (i, saved) in plan.operands.iter().enumerate() {
            if let Some(saved) = saved
                && i != output
                && i != inserted
            {
                args[i] = Some(ctx.input(saved, i)?);
            }
        }
        args[inserted] = Some(value);
        let [image, grid, seed, u, v] = args.each_ref().map(Option::as_ref);
        let grid = grid.expect("sampling grid");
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
            operands[inserted] = Some(
                args[inserted]
                    .as_ref()
                    .expect("incoming direction or cotangent")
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
