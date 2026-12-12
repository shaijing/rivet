//! Layer and RMS normalization over a trailing block of nonempty axes.
use crate::autograd::{graph::SavedTensor, sum_to_shape};
use crate::cpu_backend::{contractions::row_stats, math::FloatElement};
use crate::{DType, Error, Result, Shape, Storage, Tensor, WithDType};
use std::sync::Arc;

// Isolate the optional feature parameter metadata from unrelated graph nodes.
#[derive(Clone, Debug)]
pub(crate) struct NormRule(Box<Features>);

#[derive(Clone, Debug)]
struct Features {
    x: Option<Arc<SavedTensor>>,
    weight: Option<Arc<SavedTensor>>,
    weight_shape: Option<Shape>,
    bias_shape: Option<Shape>,
    width: usize,
    sqrt_eps: f64,
    center: bool,
}

impl NormRule {
    pub(crate) fn save(
        x: &Tensor,
        weight: Option<&Tensor>,
        bias: Option<&Tensor>,
        width: usize,
        eps: f64,
        center: bool,
    ) -> Result<Self> {
        let op = if center { "layer_norm" } else { "rms_norm" };
        let tracked_shape = |t: &Tensor| t.requires_grad().then(|| t.shape().clone());
        let weight_shape = weight.and_then(tracked_shape);
        let bias_shape = bias.and_then(tracked_shape);
        // db depends only on the seed. dw requires the unweighted normalized
        // samples. Save the scale itself only to propagate into the input.
        let saved_x = (x.requires_grad() || weight_shape.is_some())
            .then(|| x.save_value(op))
            .transpose()?;
        let saved_weight = weight
            .filter(|_| x.requires_grad())
            .map(|w| w.save_value(op))
            .transpose()?;
        Ok(Self(Box::new(Features {
            x: saved_x,
            weight: saved_weight,
            weight_shape,
            bias_shape,
            width,
            sqrt_eps: eps.sqrt(),
            center,
        })))
    }

    pub(crate) fn apply(&self, position: usize, grad: &Tensor) -> Result<Tensor> {
        let missing = Error::InvalidArgument {
            op: "normalization_backward",
            reason: "missing parameter metadata",
        };
        match position {
            0 => self.0.gradient(grad, true),
            1 => sum_to_shape(
                &self.0.gradient(grad, false)?,
                self.0.weight_shape.as_ref().ok_or(missing)?,
            ),
            2 => sum_to_shape(grad, self.0.bias_shape.as_ref().ok_or(missing)?),
            _ => Err(missing),
        }
    }
}

impl Features {
    fn gradient(&self, grad: &Tensor, input: bool) -> Result<Tensor> {
        let x = self.x.as_deref().ok_or(Error::InvalidArgument {
            op: "normalization_backward",
            reason: "missing saved input",
        })?;
        match grad.dtype() {
            DType::F32 => self.rows::<f32>(x, grad, input),
            DType::F64 => self.rows::<f64>(x, grad, input),
            dtype => Err(Error::UnsupportedDTypeForOp {
                op: "normalization_backward",
                dtype,
            }),
        }
    }

    fn rows<T: WithDType + FloatElement>(
        &self,
        x: &SavedTensor,
        grad: &Tensor,
        input: bool,
    ) -> Result<Tensor> {
        let Storage::Cpu(data) = x.storage.as_ref();
        let data = T::cpu_storage_as_slice(data)?;
        let samples = || x.layout.strided_index().map(|i| data[i].to_f64());
        let mut scales = samples();
        let mut moments = samples();
        let mut values = samples();
        let width = self.width;
        grad.with_cpu_storage_inner(|storage, layout| {
            let seed = T::cpu_storage_ref_as_slice(storage)?;
            let seeds = || layout.strided_index().map(|i| seed[i].to_f64());
            if !input {
                let mut g = seeds();
                return Tensor::from_exact_writer(grad.shape(), grad.device(), |out| {
                    for _ in 0..grad.elem_count() / width {
                        let stats =
                            row_stats(&mut scales, &mut moments, width, self.sqrt_eps, self.center);
                        for (x, dy) in values.by_ref().zip(&mut g).take(width) {
                            out.write_next(T::from_f64(stats.normalized(x) * dy))?;
                        }
                    }
                    Ok(())
                });
            }
            let weight = self
                .weight
                .as_deref()
                .map(|w| -> Result<_> {
                    let Storage::Cpu(data) = w.storage.as_ref();
                    Ok((
                        T::cpu_storage_as_slice(data)?,
                        w.layout.broadcast_as(grad.shape().clone())?,
                    ))
                })
                .transpose()?;
            let weighted = || {
                let mut weights = weight
                    .as_ref()
                    .map(|(w, l)| l.strided_index().map(|i| w[i].to_f64()));
                seeds().map(move |dy| dy * weights.as_mut().and_then(Iterator::next).unwrap_or(1.))
            };
            let mut reduction = weighted();
            let mut g = weighted();
            let mut projected = samples();
            Tensor::from_exact_writer(grad.shape(), grad.device(), |out| {
                for _ in 0..grad.elem_count() / width {
                    let stats =
                        row_stats(&mut scales, &mut moments, width, self.sqrt_eps, self.center);
                    let mut mean = 0.;
                    let mut dot = 0.;
                    for (x, dy) in projected.by_ref().zip(&mut reduction).take(width) {
                        if self.center {
                            mean += dy;
                        }
                        dot += stats.normalized(x) * dy;
                    }
                    mean /= width as f64;
                    dot /= width as f64;
                    for (x, dy) in values.by_ref().zip(&mut g).take(width) {
                        let dx = (dy - mean - stats.normalized(x) * dot) * stats.inverse();
                        out.write_next(T::from_f64(dx))?;
                    }
                }
                Ok(())
            })
        })
    }
}
