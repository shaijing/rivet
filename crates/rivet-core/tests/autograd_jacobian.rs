#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Error, Result, Tensor,
    autograd::{
        TransformError, grad, hessian, hessian_many, hvp, hvp_many, is_grad_enabled, jacfwd,
        jacfwd_many, jacrev, jacrev_many, no_grad, try_hessian_many, try_hvp_many, try_jacfwd_many,
        try_jacrev_many,
    },
};
use std::cell::Cell;

const CPU: Device = Device::Cpu;
fn scalar(v: f64) -> Result<Tensor> {
    Tensor::full(v, (), &CPU)
}

#[test]
fn rectangular_jacobians_restore_output_and_input_axis_groups() -> Result<()> {
    let x = Tensor::from_slice(&[2f64, 3.], [1, 2], &CPU)?.t()?;
    let y = Tensor::from_slice(&[4f64, 5., 6.], 3, &CPU)?;
    let inputs = [x, y];
    for width in [1, 2, 4, 20] {
        let calls = Cell::new(0);
        let f = |p: &[Tensor]| {
            calls.set(calls.get() + 1);
            Ok(vec![p[0].broadcast_mul(&p[1])?, p[0].sum_all()?])
        };
        let rev = jacrev_many(f, &inputs, width)?;
        let fwd = jacfwd_many(f, &inputs, width)?;
        assert_eq!(calls.get(), 2);
        for result in [rev, fwd] {
            assert_eq!(result[0][0].dims(), [2, 3, 2, 1]);
            assert_eq!(result[0][1].dims(), [2, 3, 3]);
            assert_eq!(result[1][0].dims(), [2, 1]);
            assert_eq!(result[1][1].dims(), [3]);
            assert_eq!(
                result[0][0].to_vec::<f64>()?,
                [4., 0., 5., 0., 6., 0., 0., 4., 0., 5., 0., 6.]
            );
            assert_eq!(
                result[0][1].to_vec::<f64>()?,
                [
                    2., 0., 0., 0., 2., 0., 0., 0., 2., 3., 0., 0., 0., 3., 0., 0., 0., 3.
                ]
            );
            assert_eq!(result[1][0].to_vec::<f64>()?, [1., 1.]);
            assert_eq!(result[1][1].to_vec::<f64>()?, [0.; 3]);
        }
    }
    Ok(())
}

#[test]
fn scalar_and_empty_blocks_are_well_defined() -> Result<()> {
    let scalar = scalar(2.)?;
    let empty = Tensor::zeros([2, 0, 3], DType::F64, &CPU)?;
    for derivative in [
        jacrev(Tensor::square)(&scalar)?,
        jacfwd(Tensor::square)(&scalar)?,
    ] {
        assert_eq!(derivative.to_scalar::<f64>()?, 4.);
    }
    for derivative in [
        hessian(Tensor::square)(&scalar)?,
        jacfwd(grad(Tensor::square))(&scalar)?,
    ] {
        assert_eq!(derivative.to_scalar::<f64>()?, 2.);
    }
    for derivative in [
        jacrev(Tensor::square)(&empty)?,
        jacfwd(Tensor::square)(&empty)?,
        hessian(Tensor::sum_all)(&empty)?,
    ] {
        assert_eq!(derivative.dims(), [2, 0, 3, 2, 0, 3]);
    }
    let x = Tensor::from_slice(&[1f64, 2.], 2, &CPU)?;
    for derivative in [
        jacrev(|t| t.narrow(0, 0, 0))(&x)?,
        jacfwd(|t| t.narrow(0, 0, 0))(&x)?,
    ] {
        assert_eq!(derivative.dims(), [0, 2]);
    }
    Ok(())
}

fn quadratic(p: &[Tensor]) -> Result<Tensor> {
    p[0].square()?
        .sum_all()?
        .add(&p[0].sum_all()?.mul(&p[1])?)?
        .add(&p[1].square()?.mul_scalar(2f64)?)
}

#[test]
fn forward_over_reverse_blocks_match_directional_products() -> Result<()> {
    let x = Tensor::from_slice(&[2f64, 3.], 2, &CPU)?.require_grad()?;
    let y = scalar(-2.)?.require_grad()?;
    let inputs = [x.clone(), y.clone()];
    let u = Tensor::from_slice(&[2f64, -1.], 2, &CPU)?.require_grad()?;
    let v = scalar(4.)?.require_grad()?;
    let answer = hvp_many(quadratic, &inputs, &[u.clone(), v.clone()])?;
    assert_eq!(answer[0].to_vec::<f64>()?, [8., 2.]);
    assert_eq!(answer[1].to_scalar::<f64>()?, 17.);
    for width in [1, 2, 7] {
        let h = hessian_many(quadratic, &inputs, width, 72)?;
        assert_eq!(h[0][0].to_vec::<f64>()?, [2., 0., 0., 2.]);
        assert_eq!(h[0][1].to_vec::<f64>()?, [1., 1.]);
        assert_eq!(h[1][0].to_vec::<f64>()?, [1., 1.]);
        assert_eq!(h[1][1].to_scalar::<f64>()?, 4.);
    }
    for arg in [x, y, u, v] {
        assert!(arg.grad()?.is_none());
    }
    Ok(())
}

#[test]
fn nonlinear_hessian_matches_grad_compositions_and_finite_difference() -> Result<()> {
    let x = Tensor::from_slice(&[0.4f64, -0.2], 2, &CPU)?;
    let v = Tensor::from_slice(&[0.3f64, 0.7], 2, &CPU)?;
    let f = |t: &Tensor| t.square()?.sum_all()?.square();
    let h = hessian(f)(&x)?;
    assert_eq!(h.dims(), [2, 2]);
    let reference = jacrev(grad(f))(&x)?.to_vec::<f64>()?;
    for derivative in [h.clone(), jacfwd(grad(f))(&x)?] {
        for (a, b) in derivative.to_vec::<f64>()?.iter().zip(&reference) {
            assert!((a - b).abs() < 1e-13);
        }
    }
    let action = hvp(f, &x, &v)?;
    let slope = grad(f);
    for eps in [1e-5, 1e-6] {
        let step = v.mul_scalar(eps)?;
        let diff = slope(&x.add(&step)?)?
            .sub(&slope(&x.sub(&step)?)?)?
            .div_scalar(2. * eps)?;
        for result in [&action, &h.mv(&v)?] {
            for (a, b) in result.to_vec::<f64>()?.iter().zip(diff.to_vec::<f64>()?) {
                assert!((a - b).abs() < 1e-8);
            }
        }
    }
    Ok(())
}

#[test]
fn invalid_requests_fail_before_callback_or_publication() -> Result<()> {
    let x = Tensor::ones(2, DType::F64, &CPU)?;
    let args = std::slice::from_ref(&x);
    let never = |_: &[Tensor]| -> Result<Tensor> { panic!("callback must not run") };
    assert!(matches!(
        hessian_many(never, args, 1, 31),
        Err(Error::InvalidArgument { op: "hessian", .. })
    ));
    // A stride-zero view can be valid while its dense Hessian cannot
    // be addressed. Reject it before tracing or allocating a basis.
    let huge = scalar(1.)?.broadcast_as([usize::MAX / 8])?;
    assert!(matches!(
        hessian_many(never, &[huge], 1, usize::MAX),
        Err(Error::InvalidArgument { op: "hessian", .. })
    ));
    assert!(hessian_many(never, args, 0, usize::MAX).is_err());
    assert!(jacfwd_many(|_| panic!("invalid chunk"), args, 0).is_err());
    assert!(jacrev_many(|_| panic!("invalid chunk"), args, 0).is_err());
    assert!(hvp_many(never, args, &[]).is_err());
    assert!(hvp_many(never, args, &[scalar(2.)?]).is_err());
    assert!(hvp_many(never, args, &[Tensor::ones(2, DType::F32, &CPU)?]).is_err());
    let vector = hessian(Tensor::square)(&x)?;
    assert_eq!(vector.dims(), &[2, 2, 2]);
    assert_eq!(vector.to_vec::<f64>()?, [2., 0., 0., 0., 0., 0., 0., 2.]);
    assert!(hvp(Tensor::square, &x, &x).is_err());
    let third = hvp(grad(|t| t.powf(3.)), &scalar(1.)?, &scalar(1.)?)?;
    assert_eq!(third.to_scalar::<f64>()?, 6.);
    Ok(())
}

#[test]
fn callback_errors_preserve_type_and_restore_both_modes() -> Result<()> {
    let inputs = [scalar(1.)?];
    no_grad(|| {
        for result in [
            try_jacrev_many(|_| Err("callback"), &inputs, 1),
            try_jacfwd_many(|_| Err("callback"), &inputs, 1),
            try_hessian_many(|_| Err("callback"), &inputs, 1, 8),
        ] {
            assert!(matches!(result, Err(TransformError::Callback("callback"))));
        }
        assert!(matches!(
            try_hvp_many(|_| Err("callback"), &inputs, &inputs),
            Err(TransformError::Callback("callback"))
        ));
        assert!(!is_grad_enabled());
    });
    assert!(is_grad_enabled());
    assert_eq!(grad(Tensor::square)(&inputs[0])?.to_scalar::<f64>()?, 2.);
    Ok(())
}

#[test]
fn jacobian_alias_and_empty_hessian_do_not_expand_the_input_basis() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 2.], 2, &CPU)?;
    let j = rivet_core::autograd::jacobian(Tensor::square)(&x)?;
    assert_eq!(j.to_vec::<f64>()?, [2., 0., 0., 4.]);
    let huge = scalar(1.)?.broadcast_as([1usize << 27])?;
    let h = hessian(|t| t.narrow(0, 0, 0))(&huge)?;
    assert_eq!(h.dims(), &[0, 1usize << 27, 1usize << 27]);
    Ok(())
}
