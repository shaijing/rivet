//! Stable softmax Jacobian and Hessian contractions over arbitrary axes.
use super::super::unary::scaled_exp;
use crate::autograd::graph::SavedTensor;
use crate::cpu_backend::math::FloatElement;
use crate::{DType, Error, Result, Storage, Tensor, WithDType};

pub(super) fn pullback(
    input: &SavedTensor,
    dim: usize,
    grad: &Tensor,
    seed: Option<&SavedTensor>,
) -> Result<Tensor> {
    match grad.dtype() {
        DType::F32 => lanes::<f32>(input, dim, grad, seed),
        DType::F64 => lanes::<f64>(input, dim, grad, seed),
        dtype => Err(Error::UnsupportedDTypeForOp {
            op: "softmax_backward",
            dtype,
        }),
    }
}

fn lanes<T: FloatElement + WithDType>(
    input: &SavedTensor,
    dim: usize,
    grad: &Tensor,
    seed: Option<&SavedTensor>,
) -> Result<Tensor> {
    let last = grad.rank() - 1;
    let width = grad.dims()[dim];
    let Storage::Cpu(data) = input.storage.as_ref();
    let samples = T::cpu_storage_as_slice(data)?;
    let x = input.layout.transpose(dim, last)?;
    let h = seed.map(|s| s.layout.transpose(dim, last)).transpose()?;
    let values = seed
        .map(|s| {
            let Storage::Cpu(data) = s.storage.as_ref();
            T::cpu_storage_as_slice(data)
        })
        .transpose()?;
    grad.with_cpu_storage_inner(|storage, layout| {
        let seeds = T::cpu_storage_ref_as_slice(storage)?;
        let g = layout.transpose(dim, last)?;
        let mut offsets = h.as_ref().map(|l| l.block_offsets(last));
        Tensor::from_exact_writer(x.shape(), grad.device(), |out| {
            for (a, b) in x.block_offsets(last).zip(g.block_offsets(last)) {
                let read = |i: usize| samples[a + i * x.stride()[last]].to_f64();
                let outer = |i: usize| seeds[b + i * g.stride()[last]].to_f64();
                let inner = offsets.as_mut().and_then(Iterator::next).map(|c| {
                    let data = values.expect("present inner seed");
                    let stride = h.as_ref().expect("present inner layout").stride()[last];
                    move |i: usize| data[c + i * stride].to_f64()
                });
                for dx in lane(width, read, outer, inner) {
                    out.write_next(T::from_f64(dx))?;
                }
            }
            Ok(())
        })?
        .transpose(dim, last)
    })
}

fn lane(
    width: usize,
    x: impl Fn(usize) -> f64,
    g: impl Fn(usize) -> f64,
    h: Option<impl Fn(usize) -> f64>,
) -> impl Iterator<Item = f64> {
    let mut pivot = 0;
    let mut max = x(0);
    let mut largest = 0f64;
    for i in 0..width {
        if x(i) > max || x(i).is_nan() {
            max = x(i);
            pivot = i;
        }
        largest = largest
            .max(g(i).abs())
            .max(h.as_ref().map_or(0., |f| f(i).abs()));
    }
    // Center on the maximal logit. For p ≈ [1, ε] this retains the ε term
    // in both coordinates. Infinite maxima share their mass as in forward.
    let delta = move |i| if x(i) == max { 0. } else { x(i) - max };
    let total = (0..width).map(|i| delta(i).exp()).sum::<f64>();
    // Reserve headroom for subtracting opposite finite extrema and summing.
    let limit = 4. * width as f64;
    let scale = if largest > f64::MAX / limit {
        limit
    } else {
        1.
    };
    let gc = centered(width, pivot, scale, total, &delta, g);
    // Differentiating with respect to the logits gives the weighted
    // covariance contraction p * ((g-Eg)(h-Eh) - Cov(g,h)).
    let second = h.map(|f| {
        let hc = centered(width, pivot, scale, total, &delta, f);
        let covariance = (0..width)
            .map(|i| scaled_exp(delta(i), gc(i), hc(i)))
            .sum::<f64>()
            / total;
        (hc, covariance)
    });
    (0..width).map(move |i| {
        let d = delta(i);
        match &second {
            Some((hc, cov)) => {
                (scaled_exp(d, gc(i), hc(i)) - scaled_exp(d, *cov, 1.)) / total * scale * scale
            }
            None => scaled_exp(d, gc(i), 1.) / total * scale,
        }
    })
}

fn centered<F: Fn(usize) -> f64, D: Fn(usize) -> f64>(
    width: usize,
    pivot: usize,
    scale: f64,
    total: f64,
    delta: &D,
    f: F,
) -> impl Fn(usize) -> f64 + use<F, D> {
    let reference = f(pivot) / scale;
    let mean = (0..width)
        .map(|i| scaled_exp(delta(i), f(i) / scale - reference, 1.))
        .sum::<f64>()
        / total;
    move |i| (f(i) / scale - reference) - mean
}
