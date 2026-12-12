#![cfg(feature = "autograd")]
use rivet_core::{
    Device, Result, Tensor,
    autograd::{Expr, TensorSpec, grad, hessian_expr, linearize_expr, make_ir},
};
const CPU: Device = Device::Cpu;
fn t(x: f64) -> Result<Tensor> {
    Tensor::full(x, (), &CPU)
}

#[test]
fn checked_directions_and_captures_preserve_formal_positions() -> Result<()> {
    let x = t(2.)?;
    let s = TensorSpec::of(&x);
    let mut leak = None;
    let p = make_ir(
        |a| {
            let u = a[0].reshape(())?;
            let v = a[0].reshape(())?;
            let y = u.square()?.mul(&v)?.mul(&a[1])?;
            let targets = [u, v];
            let ys = [y.clone()];
            let m = linearize_expr(&ys, &targets)?;
            let d = m.apply(a)?.remove(0);
            let g = m.transpose()?.apply(&a[..1])?;
            let h = hessian_expr(&ys, &targets, 1, 32)?;
            assert!(hessian_expr(&ys, &targets, 1, 31).is_err());
            leak = Some(m);
            Ok(vec![y, d, g[0].clone(), g[1].clone(), h[0][0][1].clone()])
        },
        &[s.clone(), s],
    )?;
    assert!(leak.expect("saved handle").transpose().is_err());
    for result in [
        p.run(&[x.clone(), t(3.)?])?,
        p.compile()?.run(&[x, t(3.)?])?,
    ] {
        let vals = result
            .iter()
            .map(Tensor::to_scalar::<f64>)
            .collect::<Result<Vec<_>>>()?;
        assert_eq!(vals, [24., 84., 48., 24., 12.]);
    }
    Ok(())
}

#[test]
fn checkpoint_program_only_retains_input_and_recomputes_slopes() -> Result<()> {
    let s = TensorSpec::of(&t(2.)?);
    let body = make_ir(
        |a| Ok(vec![a[0].square()?.square()?]),
        std::slice::from_ref(&s),
    )?;
    let p = make_ir(|a| Ok(vec![a[0].checkpoint(&body)?]), &[s])?;
    let pair = p.linearize()?;
    assert_eq!(pair.linear().instructions(), ["checkpoint"]);
    let (value, m) = pair.run(&[t(2.)?])?;
    assert_eq!(value[0].to_scalar::<f64>()?, 16.);
    assert_eq!(m.residuals().len(), 1);
    assert_eq!(m.residuals()[0].to_scalar::<f64>()?, 2.);
    assert_eq!(m.apply(&[t(3.)?])?[0].to_scalar::<f64>()?, 96.);
    assert_eq!(
        m.transpose()?.apply(&[t(5.)?])?[0].to_scalar::<f64>()?,
        160.
    );
    let f = p.compile()?;
    let y = grad(grad(|x| Ok(f.run(std::slice::from_ref(x))?.remove(0))))(&t(2.)?)?;
    assert_eq!(y.to_scalar::<f64>()?, 48.);
    Ok(())
}

#[test]
fn tiled_jacobians_retain_output_then_input_axis_order() -> Result<()> {
    let x = Tensor::from_slice(&[2., 3., 4., 5., 6., 7.], (2, 3), &CPU)?;
    let p = make_ir(
        |xs| {
            let y = xs[0].square()?.sum(&[1], false)?;
            let m = linearize_expr(&[y], xs)?;
            Ok(vec![
                m.jacobian(true, 2)?[0][0].clone(),
                m.jacobian(false, 1)?[0][0].clone(),
            ])
        },
        &[TensorSpec::of(&x)],
    )?;
    for block in p.compile()?.run(&[x])? {
        assert_eq!(block.dims(), [2, 2, 3]);
        assert_eq!(
            block.to_vec::<f64>()?,
            [4., 6., 8., 0., 0., 0., 0., 0., 0., 10., 12., 14.]
        );
    }
    assert!(Expr::capture(&t(1.)?).is_err());
    Ok(())
}

#[test]
fn transpose_certificate_and_directional_curvature_inside_trace() -> Result<()> {
    use rivet_core::autograd::{hvp_expr, linear_transpose_expr};
    let p = make_ir(
        |a| {
            let x = &a[0];
            let v = x.reshape(())?;
            let targets = std::slice::from_ref(&v);
            let map = linear_transpose_expr(&[v.mul(x)?], targets)?;
            assert!(linear_transpose_expr(&[v.square()?], targets).is_err());
            Ok(vec![
                map.apply(a)?.remove(0),
                hvp_expr(&v.powf(3.)?, targets, a)?.remove(0),
            ])
        },
        &[TensorSpec::of(&t(1.)?)],
    )?;
    let values = p.compile()?.run(&[t(2.)?])?;
    assert_eq!(values[0].to_scalar::<f64>()?, 4.);
    assert_eq!(values[1].to_scalar::<f64>()?, 24.);
    Ok(())
}
