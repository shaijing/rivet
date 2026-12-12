#![cfg(feature = "autograd")]
use rivet_core::{
    DType, Device, Result, Special, Tensor,
    autograd::{Primitive, TensorSpec, grad, linearize_many, make_ir},
};
use std::f64::consts::{FRAC_2_SQRT_PI, PI};

const CPU: Device = Device::Cpu;
fn scalar(x: f64) -> Result<Tensor> {
    Tensor::full(x, (), &CPU)
}
fn near(t: &Tensor, expected: f64) -> Result<()> {
    let actual = t.to_scalar::<f64>()?;
    assert!(
        (actual - expected).abs() <= 2e-12 * (1. + expected.abs()),
        "{actual} vs {expected}"
    );
    Ok(())
}

#[test]
fn analytic_slopes_curvatures_and_third_derivatives() -> Result<()> {
    let c = FRAC_2_SQRT_PI;
    let psi = -std::f64::consts::EULER_GAMMA;
    let tri = PI * PI / 6.;
    let second = -2. * 1.2020569031595942;
    let third = PI.powi(4) / 15.;
    let r = (2. / PI).sqrt();
    for (op, x, expected) in [
        (Special::Erf, 0., [0., c, 0., -2. * c]),
        (Special::Erfc, 0., [1., -c, 0., 2. * c]),
        (Special::Erfinv, 0., [0., 1. / c, 0., 2. / c.powi(3)]),
        (
            Special::Gamma,
            1.,
            [
                1.,
                psi,
                psi * psi + tri,
                psi.powi(3) + 3. * psi * tri + second,
            ],
        ),
        (Special::Lgamma, 1., [0., psi, tri, second]),
        (Special::Digamma, 1., [psi, tri, second, third]),
        (Special::Polygamma(0), 1., [psi, tri, second, third]),
        (
            Special::LogNdtr,
            0.,
            [-2f64.ln(), r, -r * r, 2. * r.powi(3) - r],
        ),
    ] {
        let value = scalar(x)?;
        let prim = Primitive::Special(op);
        let f = |t: &Tensor| prim.execute(&[t]);
        near(&f(&value)?, expected[0])?;
        near(&grad(f)(&value)?, expected[1])?;
        near(&grad(grad(f))(&value)?, expected[2])?;
        near(&grad(grad(grad(f)))(&value)?, expected[3])?;
        let inputs = std::slice::from_ref(&value);
        let mut p = make_ir(
            |a| Ok(vec![a[0].bind(prim.clone(), &[&a[0]])?]),
            &[TensorSpec::of(&value)],
        )?;
        let (_, push) = linearize_many(|a| Ok(vec![f(&a[0])?]), inputs)?;
        for map in [p.linearize()?.run(inputs)?.1, push.verified()?] {
            near(&map.apply(&[scalar(2.)?])?[0], 2. * expected[1])?;
            near(
                &map.transpose()?.apply(&[scalar(-3.)?])?[0],
                -3. * expected[1],
            )?;
        }
        for (order, expected) in expected.into_iter().enumerate() {
            if order != 0 {
                p = p.grad()?.optimized()?;
            }
            near(&p.run(inputs)?[0], expected)?;
        }
    }
    Ok(())
}

#[test]
fn scalar_boundaries_recurrences_and_empty_views() -> Result<()> {
    let x = Tensor::from_slice(
        &[-1.1f64, -1., -0., 0.25, 0.9999999999999999, 1., 1.1],
        7,
        &CPU,
    )?;
    let inv = x.erfinv()?.to_vec::<f64>()?;
    assert!(inv[0].is_nan() && inv[6].is_nan() && inv[2].is_sign_negative());
    assert_eq!(inv[1], f64::NEG_INFINITY);
    assert_eq!(inv[5], f64::INFINITY);
    near(&scalar(inv[4])?.erf()?, 0.9999999999999999)?;
    near(&scalar(-0.5)?.gamma()?, -2. * PI.sqrt())?;
    near(&scalar(-0.5)?.lgamma()?, (2. * PI.sqrt()).ln())?;
    near(&scalar(-0.5)?.polygamma(1)?, PI.powi(2) / 2. + 4.)?;
    near(&scalar(-40.)?.log_ndtr()?, -804.6084420137538)?;
    near(&grad(Tensor::log_ndtr)(&scalar(-40.)?)?, 40.02496884720726)?;
    near(&grad(grad(Tensor::log_ndtr))(&scalar(-1e30)?)?, -1.)?;
    for n in [1, 2, 3, 9, 12] {
        let t = scalar(1.5)?;
        near(
            &grad(|v| v.polygamma(n))(&t)?,
            t.polygamma(n + 1)?.to_scalar::<f64>()?,
        )?;
    }
    assert!(grad(|x| x.polygamma(u32::MAX))(&scalar(1.)?).is_err());
    assert_eq!(
        Tensor::zeros([0, 4], DType::F32, &CPU)?.erfc()?.dims(),
        [0, 4]
    );
    Ok(())
}

#[test]
fn beta_both_arguments_and_fixed_shape_incomplete_beta() -> Result<()> {
    use rivet_core::autograd::grad_wrt;
    // B(x,1)=1/x, B(1,y)=1/y. At (1,1), mixed = 2 - pi²/6.
    let args = [scalar(1.)?, scalar(1.)?];
    let f = |xs: &[Tensor]| xs[0].beta(&xs[1]);
    let g = grad_wrt(f, [0, 1])?;
    near(&f(&args)?, 1.)?;
    let first = g(&args)?;
    near(&first[0], -1.)?;
    near(&first[1], -1.)?;
    let second = grad_wrt(|xs| Ok(g(xs)?.remove(0)), [0, 1])?(&args)?;
    near(&second[0], 2.)?;
    near(&second[1], 2. - PI.powi(2) / 6.)?;
    let p = make_ir(
        |a| Ok(vec![a[0].beta(&a[1])?]),
        &args.each_ref().map(TensorSpec::of),
    )?;
    for t in p.grad()?.run(&args)? {
        near(&t, -1.)?;
    }
    near(&p.compile()?.run(&args)?[0], 1.)?;
    // I_x(2,3) = 6x² - 8x³ + 3x⁴.
    let t = scalar(0.25)?;
    let poly = |x: &Tensor| x.betainc(2., 3.);
    near(&poly(&t)?, 0.26171875)?;
    near(&grad(poly)(&t)?, 1.6875)?;
    near(&grad(grad(poly))(&t)?, 2.25)?;
    near(&grad(grad(grad(poly)))(&t)?, -30.)?;
    for (endpoint, d2, d3) in [(0., 12., -48.), (1., 0., 24.)] {
        near(&grad(grad(poly))(&scalar(endpoint)?)?, d2)?;
        near(&grad(grad(grad(poly)))(&scalar(endpoint)?)?, d3)?;
    }
    assert!(t.betainc(-1., 3.).is_err());
    assert!(t.betainc(2., f64::INFINITY).is_err());
    Ok(())
}

#[test]
fn bessel_recurrence_and_hurwitz_chain() -> Result<()> {
    let x = scalar(0.)?;
    near(&x.bessel_jn(0)?, 1.)?;
    near(&grad(|t| t.bessel_jn(1))(&x)?, 0.5)?;
    near(&grad(grad(|t| t.bessel_jn(0)))(&x)?, -0.5)?;
    let q = scalar(1.)?;
    near(&q.zeta(2.)?, PI.powi(2) / 6.)?;
    near(&grad(|x| x.zeta(2.))(&q)?, -2. * 1.2020569031595942)?;
    near(&grad(grad(|x| x.zeta(2.)))(&q)?, PI.powi(4) / 15.)?;
    assert!(q.zeta(1.).is_err());
    assert!(q.zeta(f64::NAN).is_err());
    let p = make_ir(
        |v| Ok(vec![v[0].bessel_jn(2)?, v[0].bessel_yn(2)?]),
        &[TensorSpec::of(&q)],
    )?;
    let refs = std::slice::from_ref(&q);
    let expected = p.run(refs)?;
    let got = p.compile()?.run(refs)?;
    for (a, b) in got.iter().zip(expected) {
        near(a, b.to_scalar::<f64>()?)?;
    }
    Ok(())
}
