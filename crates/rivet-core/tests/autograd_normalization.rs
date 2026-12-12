#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Result, Tensor,
    autograd::{grad, no_grad, value_and_grad_wrt},
};

const CPU: Device = Device::Cpu;

fn close(got: &Tensor, expected: &Tensor) -> Result<()> {
    assert_eq!(got.shape(), expected.shape());
    for (x, y) in got.to_vec::<f64>()?.iter().zip(expected.to_vec::<f64>()?) {
        assert!((x - y).abs() < 1e-11, "{x} != {y}");
    }
    Ok(())
}

#[test]
fn fused_and_composed_affine_normalization_match() -> Result<()> {
    let x = Tensor::arange(-6f64, 6., &CPU)?
        .reshape([2, 3, 2])?
        .transpose(1, 2)?;
    let w = Tensor::from_slice(&[2., -0.5, 1.], [1, 3], &CPU)?;
    let b = Tensor::from_slice(&[1., -1.], [2, 1], &CPU)?;
    let g = Tensor::arange(-3f64, 9., &CPU)?
        .reshape([2, 3, 2])?
        .transpose(1, 2)?;
    let inputs = [x, w, b];
    for center in [true, false] {
        let fused = |t: &[Tensor]| {
            let y = if center {
                t[0].layer_norm(&[2, 3], Some(&t[1]), Some(&t[2]), 0.25)?
            } else {
                t[0].rms_norm(&[2, 3], Some(&t[1]), 0.25)?
            };
            y.mul(&g)?.sum_all()
        };
        let composed = |t: &[Tensor]| {
            let shifted = if center {
                t[0].broadcast_sub(&t[0].mean_dims(&[-2, -1], true)?)?
            } else {
                t[0].clone()
            };
            let denom = shifted
                .square()?
                .mean_dims(&[-2, -1], true)?
                .add_scalar(0.25)?;
            // The current scalar VJP set includes exp/log, so form sqrt this way.
            let denom = denom.log()?.mul_scalar(0.5)?.exp()?;
            let y = shifted.broadcast_div(&denom)?.broadcast_mul(&t[1])?;
            let y = if center { y.broadcast_add(&t[2])? } else { y };
            y.mul(&g)?.sum_all()
        };
        let (y, grads) = value_and_grad_wrt(fused, [0, 1, 2])?(&inputs)?;
        let (reference, expected) = value_and_grad_wrt(composed, [0, 1, 2])?(&inputs)?;
        close(&y, &reference)?;
        for (actual, target) in grads.iter().zip(expected) {
            close(actual, &target)?;
        }
    }
    Ok(())
}

#[test]
fn layer_norm_handles_an_extreme_constant_and_tiny_epsilon() -> Result<()> {
    let x = Tensor::from_slice(&[f64::MAX; 2], 2, &CPU)?.require_grad()?;
    let w = Tensor::from_slice(&[2f64, 4.], 2, &CPU)?.require_grad()?;
    let y = x.layer_norm(&[2], Some(&w), None, 1e-300)?;
    assert_eq!(y.detach().to_vec::<f64>()?, [0., 0.]);
    y.sum_all()?.backward()?;
    let dx = x.grad()?.unwrap().to_vec::<f64>()?;
    assert!((dx[0] / 1e150 + 1.).abs() < 1e-12 && (dx[1] / 1e150 - 1.).abs() < 1e-12);
    assert_eq!(w.grad()?.unwrap().to_vec::<f64>()?, [0., 0.]);
    let big = Tensor::from_slice(&[1e300f64, -1e300], 2, &CPU)?;
    let dx = grad(|x| x.rms_norm(&[2], None, 1e-5)?.sum_all())(&big)?;
    for v in dx.to_vec::<f64>()? {
        assert!((v * 1e300 - 1.).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn parameter_only_edges_retain_only_required_values() -> Result<()> {
    let x = Tensor::from_slice(&[1., 3., 2., 4.], [2, 2], &CPU)?;
    let w = Tensor::ones([2], DType::F64, &CPU)?;
    let b = Tensor::full(2., (), &CPU)?.require_grad()?;
    let y = x.layer_norm(&[2], Some(&w), Some(&b), 3.)?;
    assert!(x.is_storage_unique() && w.is_storage_unique() && b.is_storage_unique());
    y.sum_all()?.backward()?;
    assert_eq!(b.grad()?.unwrap().to_scalar::<f64>()?, 4.);
    let tracked = w.require_grad()?;
    drop(w);
    let w = tracked;
    let y = x.layer_norm(&[2], Some(&w), None, 3.)?;
    assert!(!x.is_storage_unique() && w.is_storage_unique());
    y.sum_all()?.backward()?;
    assert_eq!(w.grad()?.unwrap().to_vec::<f64>()?, [-1., 1.]);
    drop(y);
    assert!(x.is_storage_unique());
    let y = no_grad(|| x.layer_norm(&[2], Some(&w), Some(&b), 1.))?;
    assert!(!y.requires_grad() && x.is_storage_unique());
    Ok(())
}

#[test]
fn empty_batch_and_zero_rms_keep_shapes_and_gradients() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::zeros([0, 2, 3], dtype, &CPU)?.require_grad()?;
        let w = Tensor::ones([1, 3], dtype, &CPU)?.require_grad()?;
        let b = Tensor::ones((), dtype, &CPU)?.require_grad()?;
        x.layer_norm(&[2, 3], Some(&w), Some(&b), 1e-5)?
            .sum_all()?
            .backward()?;
        for leaf in [&x, &w, &b] {
            let g = leaf.grad()?.unwrap();
            assert_eq!(g.shape(), leaf.shape());
            assert_eq!(g.dtype(), dtype);
            assert!(
                g.to_dtype(DType::F64)?
                    .to_vec::<f64>()?
                    .iter()
                    .all(|&n| n == 0.)
            );
        }
        let zeros = Tensor::zeros([2, 3], dtype, &CPU)?;
        let dx = grad(|t| t.rms_norm(&[3], None, 0.25)?.sum_all())(&zeros)?;
        assert_eq!(dx.to_dtype(DType::F64)?.to_vec::<f64>()?, [2.; 6]);
    }
    Ok(())
}
