//! Padding is linear in the source, with the scalar fill held fixed.
use crate::autograd::VjpRule;
use crate::{DType, Error, PadMode, PaddingSide, Result, Shape, Storage, Tensor, WithDType};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub(crate) enum PaddingRule {
    Boundary {
        mode: PadMode,
        widths: Arc<[(usize, usize)]>,
    },
    Transpose {
        mode: PadMode,
        widths: Arc<[(usize, usize)]>,
    },
    Batch {
        // One row per sample. The rank is the seed rank minus one.
        dimensions: Arc<[usize]>,
        left: bool,
    },
}

impl PaddingRule {
    pub(in crate::autograd) fn push(
        &self,
        position: usize,
        d: &Tensor,
        _shape: &Shape,
    ) -> Result<Tensor> {
        let value = match self {
            Self::Boundary { mode, widths } => d.pad(widths, *mode)?,
            Self::Transpose { mode, widths } => Self::Boundary {
                mode: *mode,
                widths: widths.clone(),
            }
            .apply(position, d)?,
            Self::Batch { .. } => unreachable!("padded batches have a joint rule"),
        };
        Ok(value)
    }

    // One padded write for the whole batch. All inactive samples can
    // share a zero-stride tensor with the final sample shape, including
    // when the longest sequence has no tangent.
    pub(in crate::autograd) fn push_batch(
        &self,
        directions: &[Option<&Tensor>],
        shape: &Shape,
    ) -> Result<Tensor> {
        let Self::Batch { left, .. } = self else {
            unreachable!("joint padding only applies to batches")
        };
        let sample = &shape.dims()[1..];
        let active = directions.iter().flatten().next().expect("planned input");
        let zero = directions
            .iter()
            .any(Option::is_none)
            .then(|| Tensor::zeros((), active.dtype(), active.device())?.broadcast_as(sample))
            .transpose()?;
        let inputs = directions
            .iter()
            .map(|d| d.or(zero.as_ref()).expect("zero for missing input"))
            .collect::<Vec<_>>();
        fn write<T: WithDType>(
            inputs: &[&Tensor],
            sample: &[usize],
            left: bool,
            fill: T,
        ) -> Result<Tensor> {
            if left {
                Tensor::pad_sequence(inputs, fill, PaddingSide::Left).map(|(batch, _)| batch)
            } else {
                Tensor::stack_padded(inputs, sample, fill)
            }
        }
        match active.dtype() {
            DType::F32 => write(&inputs, sample, *left, 0f32),
            DType::F64 => write(&inputs, sample, *left, 0f64),
            dtype => Err(Error::UnsupportedDTypeForOp {
                op: "padding_jvp",
                dtype,
            }),
        }
    }

    pub(crate) fn batch(tensors: &[&Tensor], left: bool) -> Self {
        Self::Batch {
            dimensions: tensors
                .iter()
                .flat_map(|t| t.dims().iter().copied())
                .collect(),
            left,
        }
    }

    pub(crate) fn apply(&self, position: usize, grad: &Tensor) -> Result<Tensor> {
        match self {
            Self::Batch { dimensions, left } => {
                let mut sample = grad.get(position)?;
                let rank = sample.rank();
                let dims = &dimensions[position * rank..(position + 1) * rank];
                for (axis, &size) in dims.iter().enumerate() {
                    let start = if *left && axis == 0 {
                        sample.dims()[axis] - size
                    } else {
                        0
                    };
                    sample = sample.narrow(axis, start, size)?;
                }
                Ok(sample)
            }
            Self::Boundary {
                mode: PadMode::Zero,
                widths,
            } => {
                // Constant regions have no derivative, even for non-finite seeds.
                let mut crop = grad.clone();
                for (axis, &(before, after)) in widths.iter().enumerate() {
                    crop = crop.narrow(axis, before, grad.dims()[axis] - before - after)?;
                }
                Ok(crop)
            }
            Self::Boundary { mode, widths } => {
                let value = match grad.dtype() {
                    DType::F32 => accumulate::<f32>(grad, *mode, widths),
                    DType::F64 => accumulate::<f64>(grad, *mode, widths),
                    dtype => Err(Error::UnsupportedDTypeForOp {
                        op: "pad_backward",
                        dtype,
                    }),
                }?;
                value.record([grad], || {
                    Ok(VjpRule::Padding(Self::Transpose {
                        mode: *mode,
                        widths: widths.clone(),
                    }))
                })
            }
            Self::Transpose { mode, widths } => grad.pad(widths, *mode),
        }
    }
}

// Add every strided run to its contiguous logical destination. Only axes
// through the last padded one need remapping, including corner repetitions.
fn accumulate<T: WithDType + std::ops::AddAssign>(
    grad: &Tensor,
    mode: PadMode,
    widths: &[(usize, usize)],
) -> Result<Tensor> {
    let shape = Shape::from(
        grad.dims()
            .iter()
            .zip(widths)
            .map(|(&n, &(before, after))| n - before - after)
            .collect::<Vec<_>>(),
    );
    let result = Tensor::zeros(&shape, grad.dtype(), grad.device())?;
    if result.elem_count() == 0 {
        return Ok(result);
    }
    let mut result = result
        .try_into_exclusive()
        .map_err(|_| Error::StorageAliasConflict { op: "pad_backward" })?;
    let Storage::Cpu(storage) = &mut result.storage;
    let dst = T::cpu_storage_as_mut_slice(storage)?;
    let strides = shape.stride_contiguous();
    let last = widths
        .iter()
        .rposition(|&p| p != (0, 0))
        .expect("nonzero padding");
    grad.with_cpu_storage_inner(|data, layout| {
        let src = T::cpu_storage_ref_as_slice(data)?;
        let (split, len, step) = layout.strided_suffix(last + 1);
        let mut coords = vec![0; split];
        for start in layout.block_offsets(split) {
            let mut base = 0;
            for (axis, &pos) in coords.iter().enumerate() {
                let mapped = mode
                    .source(pos, widths[axis].0, shape.dims()[axis])
                    .expect("validated nonconstant boundary");
                base += mapped * strides[axis];
            }
            for (i, output) in dst[base..base + len].iter_mut().enumerate() {
                *output += src[start + i * step];
            }
            for axis in (0..split).rev() {
                coords[axis] += 1;
                if coords[axis] < layout.dims()[axis] {
                    break;
                }
                coords[axis] = 0;
            }
        }
        Ok(())
    })?;
    Ok(result.into_tensor())
}
