#![cfg(feature = "autograd")]
use rivet_core::{
    Device, Result, Tensor,
    autograd::{
        TensorSpec, checkpoint, grad, hessian, jacfwd, jacobian, jacrev, jvp, linearize,
        linearize_many, make_ir, value_and_grad, vjp, vmap,
    },
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

fn scalar(n: f64) -> Result<Tensor> {
    Tensor::full(n, (), &Device::Cpu)
}
fn power(x: &Tensor) -> Result<Tensor> {
    x.powf(7.)
}
fn check(name: &str, f: impl FnOnce(&Tensor) -> Result<Tensor>, slope: f64) -> Result<()> {
    let x = scalar(1.25)?;
    let (_, linear) = linearize(f, &x)?;
    let map = linear.verified().unwrap_or_else(|e| panic!("{name}: {e}"));
    for reversals in 0..=2 {
        let mut l = map.clone();
        for _ in 0..reversals {
            l = l.transpose()?
        }
        for seed in [-2., 1.25] {
            let out = l.apply(&[scalar(seed)?])?;
            assert_eq!(out[0].to_scalar::<f64>()?, seed * slope, "{name}");
        }
    }
    Ok(())
}

#[test]
fn outer_transpose_on_power_transforms() -> Result<()> {
    let x = 1.25f64;
    let d1 = 7. * x.powi(6);
    let d2 = 42. * x.powi(5);
    check("grad", grad(power), d2)?;
    check(
        "value_and_grad",
        |t| {
            let (v, g) = value_and_grad(power)(t)?;
            v.add(&g)
        },
        d1 + d2,
    )?;
    check("jacfwd", jacfwd(power), d2)?;
    check("jacrev", jacrev(power), d2)?;
    check("jacobian", jacobian(power), d2)?;
    check("jvp", |t| Ok(jvp(power, t, &t.add(t)?)?.1), 98. * x.powi(6))?;
    check(
        "vjp",
        |t| vjp(power, t)?.1.apply(&t.square()?),
        56. * x.powi(7),
    )?;
    check(
        "linearize",
        |t| linearize(power, t)?.1.apply_one(&t.neg()?),
        -49. * x.powi(6),
    )?;
    check("hessian", hessian(power), 210. * x.powi(4))?;
    check("vmap", |t| vmap(power)(&t.reshape(1)?)?.sum_all(), d1)?;
    let p = make_ir(
        |x| Ok(vec![x[0].powf(7.)?]),
        &[TensorSpec::of(&scalar(1.)?)],
    )?
    .compile()?;
    check("jit", |t| Ok(p.run(std::slice::from_ref(t))?.remove(0)), d1)?;
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = calls.clone();
    check(
        "checkpoint",
        |t| {
            checkpoint(
                move |x| {
                    counter.fetch_add(1, Ordering::Relaxed);
                    power(x)
                },
                t,
            )
        },
        d1,
    )?;
    assert_eq!(calls.load(Ordering::Relaxed), 2);
    Ok(())
}

#[test]
fn frozen_weighted_coefficient_keeps_seed_and_outer_history() -> Result<()> {
    let points = [scalar(2.)?, scalar(3.)?];
    let map = linearize_many(|xs| Ok(vec![vjp(power, &xs[0])?.1.apply(&xs[1])?]), &points)?
        .1
        .verified()?;
    let dx = map.transpose()?.apply(&[scalar(1.)?])?;
    assert_eq!(dx[0].to_scalar::<f64>()?, 4032.);
    assert_eq!(dx[1].to_scalar::<f64>()?, 448.);
    let next = grad(|x| {
        let map = linearize(grad(power), x)?.1.verified()?;
        Ok(map.transpose()?.apply(&[scalar(1.)?])?.remove(0))
    });
    assert_eq!(next(&points[0])?.to_scalar::<f64>()?, 3360.);
    Ok(())
}

#[test]
fn cast_hessian_and_nonterminal_zero_keep_their_slot_types() -> Result<()> {
    let x = Tensor::full(1.25f32, (), &Device::Cpu)?;
    let (_, h) = linearize(hessian(power), &x)?;
    let ds = h.verified()?.transpose()?.apply(std::slice::from_ref(&x))?;
    assert_eq!(ds[0].to_scalar::<f32>()?, 210. * 1.25f32.powi(5));
    for n in [0., 1.] {
        let (_, map) = linearize(grad(|z| z.powf(n)), &scalar(0.)?)?;
        let pull = map.verified()?.transpose()?;
        assert_eq!(pull.apply(&[scalar(2.)?])?[0].to_scalar::<f64>()?, 0.);
    }
    Ok(())
}

#[test]
fn strided_window_transpose_and_weighted_exponent() -> Result<()> {
    let x = Tensor::arange(0f64, 12., &Device::Cpu)?
        .reshape([4, 3])?
        .t()?;
    let (_, map) = linearize(|z| z.narrow(1, 1, 2), &x)?;
    let map = map.verified()?;
    let out = map.apply(std::slice::from_ref(&x))?;
    assert_eq!(out[0].to_vec::<f64>()?, [3., 6., 4., 7., 5., 8.]);
    let reverse = map.transpose()?.apply(&out)?;
    assert_eq!(
        reverse[0].to_vec::<f64>()?,
        [0., 3., 6., 0., 0., 4., 7., 0., 0., 5., 8., 0.]
    );

    let xs = [scalar(2.)?, scalar(3.)?, scalar(5.)?];
    let (_, map) = linearize_many(
        |args| {
            let (_, pb) =
                rivet_core::autograd::vjp_many(|t| Ok(vec![t[0].pow(&t[1])?]), &args[..2])?;
            pb.apply(&args[2..])
        },
        &xs,
    )?;
    let ln = 2f64.ln();
    let xy = 5. * 4. * (1. + 3. * ln);
    let identity = [[60., xy, 12.], [xy, 5. * 8. * ln * ln, 8. * ln]];
    for (i, expected) in identity.into_iter().enumerate() {
        let values = map
            .verified()?
            .transpose()?
            .apply(&[scalar((1 - i) as f64)?, scalar(i as f64)?])?;
        for (actual, expected) in values.iter().zip(expected) {
            assert!((actual.to_scalar::<f64>()? - expected).abs() < 1e-11);
        }
    }
    Ok(())
}
