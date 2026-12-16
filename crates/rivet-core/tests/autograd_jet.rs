use rivet_core::{
    DType, Device, Result, Tensor,
    autograd::{Expr, TensorSpec, grad, jet, jet2, jvp, make_ir},
};
fn t(x: f64) -> Result<Tensor> {
    Tensor::full(x, (), &Device::Cpu)
}
fn scalars(values: &[Tensor]) -> Result<Vec<f64>> {
    values.iter().map(Tensor::to_scalar::<f64>).collect()
}
fn near(x: f64, y: f64) {
    assert!((x - y).abs() <= 3e-12 * (1. + y.abs()), "{x} vs {y}")
}
fn cube(xs: &[Expr]) -> Result<Vec<Expr>> {
    Ok(vec![xs[0].powf(3.)?])
}

#[test]
fn scaling_curved_paths_and_program_reuse() -> Result<()> {
    let primal = [t(2.)?];
    let series = [vec![t(1.)?, t(2.)?, t(0.)?, t(0.)?]];
    let (y, terms) = jet(cube, &primal, &series, true)?;
    assert_eq!(scalars(&y)?, [8.]);
    // (2+t+t²)³ = 8 + 12t + 18t² + 13t³ + 9t⁴ + 3t⁵ + t⁶
    assert_eq!(scalars(&terms[0])?, [12., 36., 78., 216.]);
    let (_, terms) = jet2(cube, &primal, &[vec![t(1.)?, t(1.)?, t(0.)?, t(0.)?]])?;
    for (&x, y) in scalars(&terms[0])?.iter().zip([12., 18., 13., 9.]) {
        near(x, y)
    }
    let spec = TensorSpec::of(&primal[0]);
    let p = make_ir(cube, &[spec])?;
    let q = p.jet(4, true)?;
    q.validate()?;
    assert_eq!(
        scalars(&q.run(&[t(0.)?, t(1.)?, t(0.)?, t(0.)?, t(0.)?])?)?,
        [0., 0., 0., 6., 0.]
    );
    assert_eq!(scalars(&p.jet(0, false)?.run(&primal)?)?, [8.]);
    let args = [t(2.)?, t(1.)?, t(2.)?, t(0.)?, t(0.)?];
    assert_eq!(
        scalars(&q.compile()?.run(&args)?)?,
        [8., 12., 36., 78., 216.]
    );
    assert_eq!(
        grad(|x| Ok(q
            .run(&[x.clone(), t(1.)?, t(0.)?, t(0.)?, t(0.)?])?
            .remove(2)))(&primal[0])?
        .to_scalar::<f64>()?,
        6.
    );
    assert!(p.jet(usize::MAX, true).is_err());
    assert!(jet(cube, &primal, &[], false).is_err());
    assert!(
        jet(
            cube,
            &primal,
            &[vec![Tensor::ones([1], DType::F64, &Device::Cpu)?]],
            false
        )
        .is_err()
    );
    Ok(())
}

fn nested(x: &Tensor, k: usize) -> Result<Tensor> {
    if k == 0 {
        return x.sin()?.mul(&x.exp()?);
    }
    Ok(jvp(|u| nested(u, k - 1), x, &t(1.)?)?.1)
}

#[test]
fn compare_nested_directional_derivatives_and_nonzero_high_orders() -> Result<()> {
    let x = t(0.3)?;
    let mut ds = vec![t(0.)?; 12];
    ds[0] = t(1.)?;
    let (_, terms) = jet(
        |v| Ok(vec![v[0].sin()?.mul(&v[0].exp()?)?, v[0].exp()?]),
        std::slice::from_ref(&x),
        &[ds],
        true,
    )?;
    for k in 1..=5 {
        near(
            terms[0][k - 1].to_scalar::<f64>()?,
            nested(&x, k)?.to_scalar::<f64>()?,
        )
    }
    for e in scalars(&terms[1])? {
        near(e, 0.3f64.exp())
    }
    let (_, coeff) = jet2(
        |a| Ok(vec![a[0].exp()?]),
        &[x],
        &[vec![t(1.)?, t(0.)?, t(0.)?]],
    )?;
    near(coeff[0][2].to_scalar::<f64>()?, 0.3f64.exp() / 6.);
    Ok(())
}

#[test]
fn independent_occurrences_and_linear_array_operations() -> Result<()> {
    let a = Tensor::from_slice(&[1., 2., 3., 4.], [2, 2], &Device::Cpu)?;
    let b = a.t()?;
    let v = a.ones_like()?;
    let w = b.ones_like()?.mul_scalar(2f64)?;
    let ids = Tensor::from_slice(&[0i64, 0], 2, &Device::Cpu)?;
    let (_, result) = jet(
        |x| {
            let product = x[0].matmul(&x[1])?;
            Ok(vec![
                product.index_select(&ids, 0)?.mean_all()?,
                product.stop_gradient()?,
            ])
        },
        &[a.clone(), b.clone()],
        &[vec![v, a.zeros_like()?], vec![w, b.zeros_like()?]],
        true,
    )?;
    assert_eq!(scalars(&result[0])?, [11., 8.]);
    for zero in &result[1] {
        assert_eq!(zero.to_vec::<f64>()?, [0.; 4])
    }
    Ok(())
}

#[test]
fn region_and_checked_custom_rule_are_differentiated() -> Result<()> {
    let s = TensorSpec::of(&t(0.)?);
    let square = make_ir(|x| Ok(vec![x[0].square()?]), std::slice::from_ref(&s))?;
    let rule = make_ir(
        |x| Ok(vec![x[0].mul(&x[1])?.mul(&x[0].scalar(3.)?)?]),
        &[s.clone(), s.clone()],
    )?;
    let custom = square.custom_jvp(&rule)?;
    let p = make_ir(
        |a| Ok(vec![a[0].cond(&custom, &square, &a[1..])?]),
        &[s.clone(), s],
    )?;
    let q = p.jet(2, true)?;
    for (flag, d) in [(0., 2.), (1., 3.)] {
        let values = q.run(&[t(flag)?, t(2.)?, t(7.)?, t(9.)?, t(1.)?, t(0.)?])?;
        assert_eq!(scalars(&values)?, [4., 2. * d, d]);
    }
    assert!(square.custom_vjp(&rule, false)?.jet(1, true).is_err());
    Ok(())
}

#[test]
fn shared_local_coefficients_avoid_exponential_region_growth() -> Result<()> {
    let p = make_ir(
        |a| Ok(vec![a[0].hypot(&a[0])?, a[0].atan2(&a[0])?, a[0].sin()?]),
        &[TensorSpec::of(&t(1.)?)],
    )?;
    let p8 = p.jet(8, true)?;
    let p12 = p.jet(12, true)?;
    // The two partials of hypot revisit the same normalized radius at
    // every order. Their shared subgraph must not branch into 2^K copies.
    assert!(p12.instructions().len() < 5 * p8.instructions().len());
    let mut args = vec![t(0.)?; 13];
    args[0] = t(1.)?;
    args[1] = t(1.)?;
    let y = scalars(&p12.run(&args)?)?;
    near(y[0], 2f64.sqrt());
    near(y[1], std::f64::consts::FRAC_PI_4);
    near(y[3], 2f64.sqrt());
    for &term in &y[15..27] {
        near(term, 0.)
    }
    near(y[38], 1f64.sin());
    Ok(())
}

#[test]
fn local_jet_rules_preserve_sigmoid_tails_and_mask_inactive_terms() -> Result<()> {
    let (_, terms) = jet(
        |xs| {
            let ratio = xs[1].div(&xs[2])?;
            Ok(vec![
                xs[0].sigmoid()?,
                xs[1].where_cond(&ratio, &xs[3])?,
                xs[3].powf(0.)?,
                xs[2].powf(1.)?,
            ])
        },
        &[t(40.)?, t(1.)?, t(2.)?, t(3.)?],
        &[
            vec![t(1.)?, t(0.)?],
            vec![t(0.)?, t(0.)?],
            vec![t(1.)?, t(0.)?],
            vec![t(f64::NAN)?, t(f64::NAN)?],
        ],
        true,
    )?;
    // sigmoid(40) rounds to one, but both derivatives remain representable.
    let tail = (-40f64).exp();
    let slopes = scalars(&terms[0])?;
    near(slopes[0] / tail, 1.);
    near(slopes[1] / tail, -1.);
    assert_eq!(scalars(&terms[1])?, [-0.25, 0.25]);
    assert_eq!(scalars(&terms[2])?, [0., 0.]);
    assert_eq!(scalars(&terms[3])?, [1., 0.]);
    Ok(())
}

#[test]
fn extrema_jet_sums_weighted_directions_across_ties() -> Result<()> {
    let x = Tensor::from_slice(&[1., 1., 3., 3.], [2, 2], &Device::Cpu)?;
    let dx = Tensor::from_slice(&[1., 3., 5., 9.], [2, 2], &Device::Cpu)?;
    let (_, terms) = jet(
        |xs| Ok(vec![xs[0].min(&[1], false)?, xs[0].max(&[1], true)?]),
        &[x],
        &[vec![dx]],
        true,
    )?;
    assert_eq!(terms[0][0].shape().dims(), &[2]);
    assert_eq!(terms[1][0].shape().dims(), &[2, 1]);
    for output in terms {
        assert_eq!(output[0].to_vec::<f64>()?, [2., 7.]);
    }
    Ok(())
}
