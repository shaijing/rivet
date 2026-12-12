#![cfg(feature = "autograd")]
use rivet_core::{
    DType, Device, Error, Result, Tensor,
    autograd::{AutogradErrorKind, TensorSpec, make_ir, transpose},
};
fn spec(shape: impl Into<rivet_core::Shape>) -> Result<TensorSpec> {
    TensorSpec::new(shape, DType::F64, Device::Cpu)
}
fn scalar(value: f64) -> Result<Tensor> {
    Tensor::full(value, (), &Device::Cpu)
}
#[test]
fn rejects_nonlinear_affine_and_cross_arena() -> Result<()> {
    for offset in [false, true] {
        let p = make_ir(
            |args| {
                let t = &args[0];
                Ok(vec![if offset {
                    t.add(&t.scalar(1.)?)?
                } else {
                    t.mul(t)?
                }])
            },
            &[spec(2)?],
        )?;
        p.validate()?;
        assert!(
            matches!(p.verify_linear(),Err(Error::Autograd(e)) if e.kind==AutogradErrorKind::InvalidProgram && e.reason.contains("instruction"))
        );
    }
    let s = spec([2, 3])?;
    assert!(
        make_ir(
            |p| Ok(vec![p[0].broadcast_as([4, 3])?]),
            std::slice::from_ref(&s)
        )
        .is_err()
    );
    make_ir(
        |outer| {
            assert!(
                make_ir(
                    |inner| Ok(vec![outer[0].add(&inner[0])?]),
                    std::slice::from_ref(&s)
                )
                .is_err()
            );
            Ok(outer.to_vec())
        },
        std::slice::from_ref(&s),
    )?;
    Ok(())
}

#[test]
fn transposes_each_use_and_rechecks_the_bound_signature() -> Result<()> {
    let program = make_ir(
        |xs| {
            let z = xs[0].add(&xs[1])?;
            let c = z.scalar(2.)?;
            let y = z.mul(&c)?.sum_all()?;
            Ok(vec![y.clone(), y])
        },
        &[spec([2, 2])?, spec(2)?, spec(3)?],
    )?;
    let linear = program.verify_linear()?;
    let proof = linear.program();
    assert_eq!(proof.residual_uses(), [vec![2]]);
    assert_eq!(proof.residual_specs(), &[spec(())?]);
    assert_eq!(proof.instructions(), ["broadcast", "add", "scale", "sum"]);
    assert!(proof.bind(&[]).is_err());
    assert!(
        matches!(proof.bind(&[Tensor::full(1f32,(),&Device::Cpu)?]),Err(Error::Autograd(e)) if e.kind==AutogradErrorKind::ResidualMismatch)
    );
    let t = transpose(proof)?.bind(linear.residuals())?;
    let g = t.apply(&[scalar(3.)?, scalar(-1.)?])?;
    assert_eq!(g[0].to_vec::<f64>()?, [4.; 4]);
    assert_eq!(g[1].to_vec::<f64>()?, [8.; 2]);
    assert_eq!(g[2].to_vec::<f64>()?, [0.; 3]);
    let d = [
        Tensor::eye(2, 2, 0, DType::F64, &Device::Cpu)?,
        Tensor::from_slice(&[1., 0.], 2, &Device::Cpu)?,
        g[2].clone(),
    ];
    for map in [linear.clone(), t.transpose()?] {
        assert_eq!(map.apply_once(&d)?[0].to_scalar::<f64>()?, 8.);
    }
    assert_eq!(
        proof.bind(&[scalar(-1.)?])?.apply(&d)?[0].to_scalar::<f64>()?,
        -4.
    );
    Ok(())
}

#[test]
fn empty_broadcast_and_noncontiguous_direction() -> Result<()> {
    let f = make_ir(
        |xs| {
            Ok(vec![
                xs[0].broadcast_as([0, 3])?.sum_all()?,
                xs[1].permute(&[1, 0])?.reshape(6)?,
            ])
        },
        &[spec([1, 3])?, spec([2, 3])?],
    )?;
    let t = f.verify_linear()?.transpose()?;
    let values = t.apply(&[scalar(2.)?, Tensor::arange(1f64, 7., &Device::Cpu)?])?;
    assert_eq!(values[0].to_vec::<f64>()?, [0.; 3]);
    assert_eq!(values[1].to_vec::<f64>()?, [1., 3., 5., 2., 4., 6.]);
    Ok(())
}
