#![cfg(feature = "autograd")]

use rivet_core::{
    Device, Result, Tensor,
    autograd::{grad, grad_wrt, vjp},
};

const CPU: Device = Device::Cpu;

fn check(actual: f64, expected: f64) {
    assert_eq!(actual.is_sign_negative(), expected.is_sign_negative());
    assert!(
        (actual - expected).abs() <= 2e-15 * expected.abs(),
        "{actual} != {expected}"
    );
}

#[test]
fn constant_input_keeps_the_upstream_edge() -> Result<()> {
    type Unary = fn(&Tensor) -> Result<Tensor>;
    let s = 1. / (1. + (-0.5f64).exp());
    let cases: [(Unary, f64); 8] = [
        (Tensor::sin, 0.5f64.cos()),
        (Tensor::sigmoid, s * (1. - s)),
        (Tensor::sqrt, 0.5f64.sqrt()),
        (Tensor::tanh, 0.5f64.cosh().powi(-2)),
        (Tensor::softplus, s),
        (|x| x.powf(3.), 0.75),
        (Tensor::exp, 0.5f64.exp()),
        (Tensor::square, 1.),
    ];
    let a = Tensor::full(2f64, (), &CPU)?.require_grad()?;
    let z = Tensor::full(0.5f64, (), &CPU)?;
    for (op, expected) in cases {
        let mixed = grad(|t| grad(|b| op(b)?.mul(t))(&z))(&a)?;
        check(mixed.to_scalar()?, expected);
        let db = grad_wrt(|p| p[0].mul(&op(&p[1])?), [1])?;
        let da = grad_wrt(|p| p[0].mul(&op(&p[1])?), [0])?;
        let args = [z.clone(), z.clone()];
        check(
            grad_wrt(|p| Ok(db(p)?.remove(0)), [0])?(&args)?[0].to_scalar()?,
            expected,
        );
        check(
            grad_wrt(|p| Ok(da(p)?.remove(0)), [1, 0])?(&args)?[0].to_scalar()?,
            expected,
        );
    }
    assert!(a.grad()?.is_none());
    Ok(())
}

#[test]
fn nested_pullback_records_noncontiguous_seed_and_releases_storage() -> Result<()> {
    let x = Tensor::from_slice(&[0.1f64, 0.2, 0.3, 0.4], [2, 2], &CPU)?.t()?;
    let weak = x.weak_storage();
    let g = Tensor::from_slice(&[-2f64, 3., 4., 1.], [2, 2], &CPU)?.t()?;
    let dx = grad(|s| vjp(Tensor::sin, &x)?.1.apply(s)?.mul(&g)?.sum_all())(&g)?;
    let expected = x.cos()?.mul(&g)?;
    assert_eq!(dx.to_vec::<f64>()?, expected.to_vec::<f64>()?);
    let both = grad(|t| vjp(Tensor::sin, t)?.1.apply(t)?.sum_all())(&x)?;
    let analytic = x.cos()?.sub(&x.sin()?.mul(&x)?)?;
    assert_eq!(both.to_vec::<f64>()?, analytic.to_vec::<f64>()?);
    drop(x);
    assert!(weak.upgrade().is_none());
    Ok(())
}

#[test]
fn reciprocal_and_exponential_keep_the_final_scale() -> Result<()> {
    let x = Tensor::from_slice(&[1e300f64, 1e-300], 2, &CPU)?;
    let dx = vjp(Tensor::recip, &x)?.1.apply(&x)?.to_vec::<f64>()?;
    check(dx[0], -1e-300);
    check(dx[1], -1e300);
    let dx = vjp(Tensor::rsqrt, &x)?.1.apply(&x)?.to_vec::<f64>()?;
    check(dx[0], -5e-151);
    check(dx[1], -5e149);

    let x = Tensor::full(-1000f64, (), &CPU)?;
    let g = Tensor::full(1e300f64, (), &CPU)?;
    let dx = grad(|t| vjp(Tensor::exp, t)?.1.apply(&g))(&x)?;
    // exp(-1000) * 10^300, rounded from an 80-digit decimal evaluation.
    check(dx.to_scalar()?, 5.075958897549457e-135);
    let mixed = grad(|t| vjp(Tensor::exp, &x)?.1.apply(t)?.mul(&g))(&g)?;
    check(mixed.to_scalar()?, 5.075958897549457e-135);
    // Even a normal exp can rescue two cotangents whose product underflows.
    let x = Tensor::full(690f64, (), &CPU)?;
    let g = Tensor::full(1e-300f64, (), &CPU)?;
    let hvp = grad(|t| vjp(Tensor::exp, t)?.1.apply(&g)?.mul(&g))(&x)?;
    check(hvp.to_scalar()?, 4.60460640478299e-301);
    Ok(())
}

#[test]
fn softmax_preserves_small_terms_and_finite_maximal_seeds() -> Result<()> {
    let x = Tensor::from_slice(&[0f64, -1000., 0., -2.], [2, 2], &CPU)?.t()?;
    let g = Tensor::from_slice(&[0f64, 1e300, f64::MAX, -f64::MAX], [2, 2], &CPU)?.t()?;
    let softmax = |t: &Tensor| t.softmax(0);
    let dx = vjp(softmax, &x)?.1.apply(&g)?;
    let dg = grad(|s| vjp(softmax, &x)?.1.apply(s)?.mul(&g)?.sum_all())(&x)?;
    assert_eq!(dx.to_vec::<f64>()?, dg.to_vec::<f64>()?);
    let expected = [-5.075958897549457e-135, 3.774924953689278e307];
    let output = dx.to_vec::<f64>()?;
    for i in 0..2 {
        check(output[i], expected[i]);
        check(output[i + 2], -expected[i]);
    }
    Ok(())
}
