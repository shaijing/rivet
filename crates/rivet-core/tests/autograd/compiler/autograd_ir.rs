#![cfg(feature = "autograd")]
use rivet_core::{
    DType, Device, Result, Tensor,
    autograd::{Primitive, TensorSpec, eval_shape, grad, make_ir},
};

fn scalar(x: f64) -> Result<Tensor> {
    Tensor::full(x, (), &Device::Cpu)
}

#[test]
fn abstract_evaluation_and_trace_escape() -> Result<()> {
    let large = TensorSpec::new([1_000_000, 1], DType::F64, Device::Cpu)?;
    let row = TensorSpec::new([1, 2048], DType::F64, Device::Cpu)?;
    let mut leaked = None;
    let result = eval_shape(
        |args| {
            let z = args[0].add(&args[1])?;
            leaked = Some(z.clone());
            Ok(vec![z.sum(&[1], false)?, z])
        },
        &[large, row],
    )?;
    assert_eq!(result[0].shape.dims(), &[1_000_000]);
    assert_eq!(result[1].shape.dims(), &[1_000_000, 2048]);
    assert!(leaked.unwrap().sin().is_err());
    Ok(())
}

#[test]
fn partial_evaluation_cse_dce_and_outer_history() -> Result<()> {
    let x = scalar(2.)?;
    let spec = TensorSpec::of(&x);
    let f = make_ir(
        |args| {
            let x = &args[0];
            let y = &args[1];
            let _dead = x.cos()?;
            let a = x.mul(&y.square()?)?;
            let b = x.mul(&y.square()?)?;
            Ok(vec![a.add(&b)?])
        },
        &[spec.clone(), spec],
    )?;
    assert_eq!(f.instructions().len(), 6);
    assert_eq!(f.pruned().instructions().len(), 5);
    assert_eq!(f.optimized()?.instructions().len(), 3);
    let fixed = f.specialize(&[None, Some(scalar(3.)?)])?;
    assert_eq!(fixed.inputs().len(), 1);
    assert_eq!(fixed.instructions().len(), 3);
    assert!(matches!(fixed.instructions()[0].op, Primitive::Constant(_)));
    let run = |t: &Tensor| Ok(fixed.run(std::slice::from_ref(t))?.remove(0));
    assert_eq!(run(&x)?.to_scalar::<f64>()?, 36.);
    assert_eq!(grad(run)(&x)?.to_scalar::<f64>()?, 18.);
    assert!(fixed.specialize(&[Some(x.require_grad()?)]).is_err());
    Ok(())
}

#[test]
fn optimization_preserves_signed_zero_and_repeated_outputs() -> Result<()> {
    let x = scalar(1.)?;
    let f = make_ir(
        |xs| {
            let plus = xs[0].scalar(0.)?;
            Ok(vec![plus.clone(), xs[0].scalar(-0.)?, plus])
        },
        &[TensorSpec::of(&x)],
    )?
    .optimized()?;
    assert_eq!(f.instructions().len(), 2);
    let ys = f.run(&[x])?;
    assert!(ys[0].to_scalar::<f64>()?.is_sign_positive());
    assert!(ys[1].to_scalar::<f64>()?.is_sign_negative());
    assert_eq!(ys[0].id(), ys[2].id());
    Ok(())
}

#[test]
fn pure_trace_rejects_implicit_rng_and_releases_residuals() -> Result<()> {
    let x = scalar(2.)?;
    let mut rng = rivet_core::Generator::new(52);
    let spec = TensorSpec::of(&x);
    let bad = make_ir(
        |args| {
            let _ = rng.next_u64();
            Ok(args.to_vec())
        },
        std::slice::from_ref(&spec),
    );
    assert!(bad.is_err());
    assert_eq!(rng.state(), 52);
    let weak = x.weak_storage();
    let program = make_ir(
        |args| Ok(vec![args[0].mul(&args[0].constant(&x)?)?]),
        &[spec],
    )?;
    drop(x);
    assert!(weak.upgrade().is_some());
    assert_eq!(program.residuals().count(), 1);
    drop(program);
    assert!(weak.upgrade().is_none());
    Ok(())
}
