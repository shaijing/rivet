#![cfg(feature = "autograd")]
use rivet_core::{
    DType, Device, Result, Tensor,
    autograd::{TensorSpec, grad, jvp, make_ir, vjp},
};

fn scalar(x: f64) -> Result<Tensor> {
    Tensor::full(x, (), &Device::Cpu)
}

#[test]
fn modified_derivative_survives_every_interpreter() -> Result<()> {
    let spec = TensorSpec::of(&scalar(2.)?);
    let p = make_ir(|xs| Ok(vec![xs[0].square()?]), std::slice::from_ref(&spec))?;
    let rule = make_ir(
        |xs| Ok(vec![xs[0].scalar(3.)?.mul(&xs[0])?.mul(&xs[1])?]),
        &[spec.clone(), spec],
    )?;
    let x = scalar(2.)?;
    let v = scalar(5.)?;
    let g = scalar(7.)?;
    for op in [p.custom_jvp(&rule)?, p.custom_vjp(&rule, true)?] {
        let input = std::slice::from_ref(&x);
        let f = |t: &Tensor| Ok(op.run(std::slice::from_ref(t))?.remove(0));
        let (y, push) = op.linearize()?.run(input)?;
        assert_eq!(y[0].to_scalar::<f64>()?, 4.);
        assert_eq!(
            push.apply(std::slice::from_ref(&v))?[0].to_scalar::<f64>()?,
            30.
        );
        assert_eq!(
            push.transpose()?.apply(std::slice::from_ref(&g))?[0].to_scalar::<f64>()?,
            42.
        );
        assert_eq!(
            op.jvp()?.run(&[x.clone(), v.clone()])?[1].to_scalar::<f64>()?,
            30.
        );
        assert_eq!(
            op.vjp()?.run(&[x.clone(), g.clone()])?[0].to_scalar::<f64>()?,
            42.
        );
        assert_eq!(op.grad()?.grad()?.run(input)?[0].to_scalar::<f64>()?, 3.);
        assert_eq!(grad(grad(f))(&x)?.to_scalar::<f64>()?, 3.);
        assert_eq!(jvp(f, &x, &v)?.1.to_scalar::<f64>()?, 30.);
        assert_eq!(vjp(f, &x)?.1.apply(&g)?.to_scalar::<f64>()?, 42.);
        let compiled = op.compile()?;
        let native = |t: &Tensor| Ok(compiled.run(std::slice::from_ref(t))?.remove(0));
        assert_eq!(grad(native)(&x)?.to_scalar::<f64>()?, 6.);
        assert_eq!(grad(grad(native))(&x)?.to_scalar::<f64>()?, 3.);
        let batched = op.grad()?.vmap(3, &[Some(0)], &[Some(0)])?.compile()?;
        assert_eq!(
            batched.run(&[Tensor::from_slice(&[2., 3., 4.], 3, &Device::Cpu)?])?[0]
                .to_vec::<f64>()?,
            [6., 9., 12.]
        );
    }
    let restricted = p.custom_vjp(&rule, false)?;
    assert_eq!(restricted.grad()?.run(&[x])?[0].to_scalar::<f64>()?, 6.);
    assert!(restricted.jvp().is_err());
    assert!(restricted.linearize().is_err());
    assert!(restricted.grad()?.grad().is_err());
    Ok(())
}

#[test]
fn both_modes_reject_hidden_nonlinearity_before_execution() -> Result<()> {
    let s = TensorSpec::new((), DType::F64, Device::Cpu)?;
    let x = make_ir(|xs| Ok(xs.to_vec()), std::slice::from_ref(&s))?;
    let pair = [s.clone(), s];
    for bad in [
        make_ir(|t| Ok(vec![t[1].square()?]), &pair)?,
        make_ir(|t| Ok(vec![t[1].add(&t[0])?]), &pair)?,
        make_ir(|t| Ok(vec![t[1].mul(&t[1].stop_gradient()?)?]), &pair)?,
        make_ir(|t| Ok(vec![t[0].clone()]), &pair)?,
        make_ir(|t| Ok(vec![t[1].reshape(1)?]), &pair)?,
    ] {
        assert!(x.custom_jvp(&bad).is_err());
        assert!(x.custom_vjp(&bad, true).is_err());
    }
    Ok(())
}

#[test]
fn shared_inputs_and_multioutput_rules_keep_argument_order() -> Result<()> {
    let s = TensorSpec::new((), DType::F64, Device::Cpu)?;
    let primal = make_ir(
        |t| Ok(vec![t[0].mul(&t[1])?, t[0].add(&t[1])?]),
        &[s.clone(), s.clone()],
    )?;
    let rule = make_ir(
        |t| {
            Ok(vec![
                t[1].mul(&t[2])?.add(&t[0].mul(&t[3])?)?,
                t[2].sub(&t[3])?,
            ])
        },
        &vec![s; 4],
    )?;
    let q = primal.custom_jvp(&rule)?;
    let x = scalar(2.)?;
    let (_, map) = q.linearize()?.run(&[x.clone(), x.clone()])?;
    let output = map.apply(&[scalar(4.)?, scalar(5.)?])?;
    assert_eq!(output[0].to_scalar::<f64>()?, 18.);
    assert_eq!(output[1].to_scalar::<f64>()?, -1.);
    let pull = map.transpose()?.apply(&[scalar(1.)?, scalar(4.)?])?;
    assert_eq!(pull[0].to_scalar::<f64>()?, 6.);
    assert_eq!(pull[1].to_scalar::<f64>()?, -2.);
    let fused = make_ir(
        |xs| q.replay(&[xs[0].clone(), xs[0].clone()]),
        &[TensorSpec::of(&x)],
    )?
    .compile()?;
    assert_eq!(fused.run(&[x])?[0].to_scalar::<f64>()?, 4.);
    Ok(())
}

#[test]
fn custom_symbolic_zero_and_missing_rule_are_distinct() -> Result<()> {
    use rivet_core::autograd::{CustomJvp, Tangent, custom_jvp};
    struct Frozen;
    impl CustomJvp for Frozen {
        fn forward(&self, x: &[Tensor]) -> Result<Vec<Tensor>> {
            Ok(vec![x[0].square()?])
        }
        fn jvp_symbolic(&self, _: &[Tensor], _: &[Tensor]) -> Result<Vec<Tangent>> {
            Ok(vec![Tangent::Zero])
        }
    }
    struct Missing;
    impl CustomJvp for Missing {
        fn forward(&self, x: &[Tensor]) -> Result<Vec<Tensor>> {
            Ok(x.to_vec())
        }
    }
    let x = scalar(3.)?;
    let op = |t: &Tensor| Ok(custom_jvp(Frozen, std::slice::from_ref(t))?.remove(0));
    let (y, dy) = jvp(op, &x, &x)?;
    assert_eq!(y.to_scalar::<f64>()?, 9.);
    assert_eq!(dy.to_scalar::<f64>()?, 0.);
    assert_eq!(grad(op)(&x)?.to_scalar::<f64>()?, 0.);
    assert!(grad(|t| Ok(custom_jvp(Missing, std::slice::from_ref(t))?.remove(0)))(&x).is_err());
    Ok(())
}

#[test]
fn eager_freeze_inlines_mixed_arity_and_discards_rule() -> Result<()> {
    use rivet_core::autograd::{CustomJvp, custom_jvp, linearize_many};
    use std::sync::Arc;
    struct Rule(Arc<()>);
    impl CustomJvp for Rule {
        fn forward(&self, x: &[Tensor]) -> Result<Vec<Tensor>> {
            let _ = &self.0;
            Ok(vec![x[0].square()?, x[0].to_dtype(DType::F32)?])
        }
        fn jvp(&self, p: &[Tensor], d: &[Tensor]) -> Result<Vec<Tensor>> {
            Ok(vec![
                p[0].mul(&d[0])?.mul_scalar(3.)?,
                d[0].neg()?.to_dtype(DType::F32)?,
            ])
        }
    }
    let token = Arc::new(());
    let weak = Arc::downgrade(&token);
    let (_, push) = linearize_many(|x| custom_jvp(Rule(token), x), &[scalar(2.)?])?;
    let m = push.verified()?;
    drop(push);
    assert!(weak.upgrade().is_none());
    let out = m.apply(&[scalar(3.)?])?;
    assert_eq!(out[0].to_scalar::<f64>()?, 18.);
    assert_eq!(out[1].to_scalar::<f32>()?, -3.);
    let g = m
        .transpose()?
        .apply(&[scalar(1.)?, scalar(4.)?.to_dtype(DType::F32)?])?;
    assert_eq!(g[0].to_scalar::<f64>()?, 2.);
    Ok(())
}
