//! Public vectorization transform. Axis specifications are flat, like DiffValue.

use crate::tensor::{TransformContext as Context, TransformKind::Vmap};
use crate::{DiffValue, Error, Result, Tensor};

/// An axis for all tensor leaves, or one axis per leaf. None means unmapped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VmapAxes {
    All(Option<isize>),
    Each(Vec<Option<isize>>),
}

impl Default for VmapAxes {
    fn default() -> Self {
        Self::All(Some(0))
    }
}

impl VmapAxes {
    fn expand(&self, len: usize, reason: &'static str) -> Result<Vec<Option<isize>>> {
        match self {
            Self::All(axis) => Ok(vec![*axis; len]),
            Self::Each(axes) if axes.len() == len => Ok(axes.clone()),
            _ => Err(invalid(reason)),
        }
    }
}

/// By default map all leading axes and infer the batch size from the inputs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VmapOptions {
    pub in_axes: VmapAxes,
    pub out_axes: VmapAxes,
    pub axis_size: Option<usize>,
}

fn invalid(reason: &'static str) -> Error {
    Error::InvalidArgument { op: "vmap", reason }
}

/// Vectorize a function over the leading axis of each input and output.
pub fn vmap<I: DiffValue, O: DiffValue>(f: impl FnOnce(&I) -> Result<O>, inputs: &I) -> Result<O> {
    vmap_with_options(f, inputs, &VmapOptions::default())
}

/// Invoke the callback once on logical samples. Signed input axes refer to
/// the physical inputs. Signed output axes refer to the final result rank.
/// Unmapped results are repeated unless the requested output axis is None.
pub fn vmap_with_options<I: DiffValue, O: DiffValue>(
    f: impl FnOnce(&I) -> Result<O>,
    inputs: &I,
    options: &VmapOptions,
) -> Result<O> {
    Context::scope(Vmap, || {
        let mut xs = inputs.tensors();
        let axes = options
            .in_axes
            .expand(xs.len(), "in_axes must match the input count")?;
        let mut size = options.axis_size;
        if let Some(n) = size {
            Context::check_batch_size(n)?;
        }
        for (x, axis) in xs.iter_mut().zip(axes) {
            if let Some(axis) = axis {
                let dim = x.normalize_axis(axis)?;
                size = Some(x.dims()[dim]);
                *x = x.as_batch_tracer(dim)?;
            } else {
                x.check_operand(Context::current())?;
            }
        }
        let size = size.ok_or_else(|| invalid("axis_size is required without mapped inputs"))?;
        let mut ys = f(&I::from_tensors(xs)?)?.tensors();
        let axes = options
            .out_axes
            .expand(ys.len(), "out_axes must match the output count")?;
        for (y, axis) in ys.iter_mut().zip(axes) {
            y.check_operand(Context::current())?;
            let mapped = y.batch_dim();
            let Some(axis) = axis else {
                if mapped.is_some() {
                    return Err(invalid("out_axes cannot be None for a mapped output"));
                }
                continue;
            };
            let dest = y.normalize_insert_axis(axis)?;
            let value = y.primal()?;
            *y = Context::with_parent(|| match mapped {
                Some(src) => move_axis(value, src, dest),
                None => {
                    let mut shape = value.dims().to_vec();
                    shape.insert(dest, size);
                    value.unsqueeze(dest)?.broadcast_as(shape)
                }
            })?;
        }
        O::from_tensors(ys)
    })
}

pub(super) fn move_axis(x: &Tensor, src: usize, dest: usize) -> Result<Tensor> {
    if src == dest {
        return Ok(x.clone());
    }
    let mut axes: Vec<_> = (0..x.rank()).collect();
    axes.remove(src);
    axes.insert(dest, src);
    x.permute(&axes)
}
