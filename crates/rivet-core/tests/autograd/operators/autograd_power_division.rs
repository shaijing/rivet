#![cfg(feature = "autograd")]

use rivet_core::{
    Device, Result, Tensor,
    autograd::{grad, grad_wrt, vjp},
};

const CPU: Device = Device::Cpu;

#[test]
fn power_vjps_round_once_after_scaling() -> Result<()> {
    for (base, n, seed) in [(0.5f32, 4, 1e38f32), (1e-25, 3, 1e30), (1e20, 3, 1e-20)] {
        let x = Tensor::full(base, (), &CPU)?;
        let g = Tensor::full(seed, (), &CPU)?;
        let e = Tensor::full(n as f32, (), &CPU)?;
        let i = Tensor::full(n, (), &CPU)?;
        let expected = (f64::from(seed) * f64::from(n) * f64::from(base).powi(n - 1)) as f32;
        for pb in [
            vjp(|t| t.powf(f64::from(n)), &x)?.1,
            vjp(|t| t.pow(&e), &x)?.1,
            vjp(|t| t.powi(&i), &x)?.1,
            vjp(|t| t.powi_scalar(n as u32), &x)?.1,
        ] {
            assert_eq!(pb.apply(&g)?.to_scalar::<f32>()?, expected);
        }
    }
    Ok(())
}

#[test]
fn strided_seed_and_broadcast_power_and_division() -> Result<()> {
    let x = Tensor::from_slice(&[1e-20f32, 2e-20], [2, 1], &CPU)?;
    let y = Tensor::from_slice(&[1e20f32, -1e20], [2], &CPU)?;
    let g = Tensor::from_slice(&[1e30f32, 2e30, 3e30, 4e30], [2, 2], &CPU)?.t()?;
    let (_, pb) = vjp(|t| x.broadcast_div(t), &y)?;
    let dy = pb.apply(&g)?.to_vec::<f32>()?;
    let n = Tensor::from_slice(&[3i32, 3], [2], &CPU)?;
    let (_, pb) = vjp(|t| t.powi(&n), &x)?;
    let dx = pb.apply(&g)?.to_vec::<f32>()?;
    for (actual, expected) in [
        (dy[0], -5e-30f32),
        (dy[1], -11e-30),
        (dx[0], 12e-10),
        (dx[1], 72e-10),
    ] {
        assert!(
            (actual / expected - 1.).abs() <= 4. * f32::EPSILON,
            "{actual} != {expected}"
        );
    }
    Ok(())
}

#[test]
fn second_weighted_partials_keep_outer_history() -> Result<()> {
    let x = Tensor::full(1e-200f64, (), &CPU)?;
    let g = Tensor::full(1e300f64, (), &CPU)?;
    let y = Tensor::full(1e200f64, (), &CPU)?;
    let h = grad(grad(|t| t.powi_scalar(4)?.mul(&g)))(&x)?;
    assert!((h.to_scalar::<f64>()? / 12e-100 - 1.).abs() < 1e-14);
    let first = grad_wrt(|p| p[0].div(&p[1])?.mul(&p[2]), [1])?;
    let second = grad_wrt(|p| Ok(first(p)?.remove(0)), [2, 1, 0])?;
    let grad = second(&[g.clone(), y, g])?;
    for (actual, expected) in grad.iter().zip([-1e-100, 2., -1e-100]) {
        assert!((actual.to_scalar::<f64>()? / expected - 1.).abs() < 1e-14);
    }
    Ok(())
}
