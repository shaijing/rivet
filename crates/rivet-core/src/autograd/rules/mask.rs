//! Masked operations are linear for a fixed U8 mask. The adjoint of
//! selection writes to logical coordinates, before undoing broadcasts.
use crate::autograd::{VjpRule, graph::SavedTensor, sum_to_shape};
use crate::{DType, Error, Result, Shape, Storage, Tensor, WithDType};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub(crate) enum MaskRule {
    Select {
        mask: Arc<SavedTensor>,
        input: Shape,
    },
    Scatter(Arc<SavedTensor>),
    Reduce(Box<Reduction>),
}

#[derive(Clone, Debug)]
pub(crate) struct Reduction {
    mask: Arc<SavedTensor>,
    kept: Shape,
    axes: Option<Vec<isize>>,
}

impl MaskRule {
    pub(in crate::autograd) fn push(
        &self,
        _position: usize,
        d: &Tensor,
        shape: &Shape,
    ) -> Result<Tensor> {
        let value = match self {
            Self::Select { mask, .. } => d.mask_select(&Tensor::from_saved(mask)?)?,
            Self::Scatter(mask) => expand(mask, d)?,
            Self::Reduce(group) => {
                let flags = Tensor::from_saved(&group.mask)?;
                let kept = if let Some(axes) = &group.axes {
                    d.masked_mean(&flags, Some(axes), true)?
                } else {
                    // Sum stores only the retained shape. A reduced singleton
                    // is equivalent to a masked identity before reshaping.
                    let axes = d
                        .dims()
                        .iter()
                        .zip(group.kept.dims())
                        .enumerate()
                        .filter_map(|(i, (from, to))| (from != to).then_some(i as isize))
                        .collect::<Vec<_>>();
                    d.masked_sum(&flags, Some(&axes), true)?
                };
                kept.reshape(shape)?
            }
        };
        Ok(value)
    }

    pub(crate) fn apply(&self, grad: &Tensor) -> Result<Tensor> {
        match self {
            Self::Select { mask, input } => {
                let expanded = expand(mask, grad)?;
                sum_to_shape(&expanded, input)
            }
            Self::Scatter(mask) => grad.mask_select(&Tensor::from_saved(mask)?),
            Self::Reduce(group) => {
                let flags = Tensor::from_saved(&group.mask)?;
                let zero = Tensor::zeros((), grad.dtype(), grad.device())?;
                let mut seed = grad.reshape(&group.kept)?;
                if let Some(axes) = &group.axes {
                    // Nonzero bytes all count as one. Never divide by zero,
                    // even on lanes discarded by the final selection.
                    let count = flags
                        .ne_scalar(0u8)?
                        .to_dtype(DType::F64)?
                        .sum_dims(axes, true)?;
                    let divisor = count.clamp_min(1f64)?.to_dtype(grad.dtype())?;
                    seed = seed.div(&divisor)?;
                }
                flags.where_cond(&seed, &zero)
            }
        }
    }
}

fn expand(mask: &Arc<SavedTensor>, grad: &Tensor) -> Result<Tensor> {
    match grad.dtype() {
        DType::F32 => scatter::<f32>(mask, grad)?,
        DType::F64 => scatter::<f64>(mask, grad)?,
        dtype => {
            return Err(Error::UnsupportedDTypeForOp {
                op: "mask_select_backward",
                dtype,
            });
        }
    }
    .record([grad], || {
        Ok(VjpRule::Mask(MaskRule::Scatter(mask.clone())))
    })
}

fn scatter<T: WithDType + Default>(mask: &SavedTensor, grad: &Tensor) -> Result<Tensor> {
    let Storage::Cpu(data) = mask.storage.as_ref();
    let flags = u8::cpu_storage_as_slice(data)?;
    grad.with_cpu_storage_inner(|storage, layout| {
        let data = T::cpu_storage_ref_as_slice(storage)?;
        let mut it = layout.strided_index();
        Tensor::from_exact_try_iter(
            mask.layout.strided_index().map(|i| {
                if flags[i] == 0 {
                    Ok(T::default())
                } else {
                    it.next().map(|j| data[j]).ok_or(Error::StorageOutOfBounds)
                }
            }),
            mask.layout.shape(),
            grad.device(),
        )
    })
}

impl Tensor {
    pub(crate) fn record_masked(
        self,
        input: &Self,
        mask: &Self,
        axes: &[usize],
        mean: bool,
    ) -> Result<Self> {
        self.record([input], || {
            let mut dims = input.dims().to_vec();
            for &axis in axes {
                dims[axis] = 1;
            }
            Ok(VjpRule::Mask(MaskRule::Reduce(Box::new(Reduction {
                mask: mask.save_value(if mean { "masked_mean" } else { "masked_sum" })?,
                kept: dims.into(),
                axes: mean.then(|| axes.iter().map(|&a| a as isize).collect()),
            }))))
        })
    }
}

impl Reduction {
    pub(in crate::autograd) fn inspection(&self) -> (&'static str, usize) {
        use crate::autograd::inspection::saved_bytes;

        let name = if self.axes.is_some() {
            "masked_mean"
        } else {
            "masked_sum"
        };
        (name, saved_bytes([Some(&self.mask)]))
    }
}
