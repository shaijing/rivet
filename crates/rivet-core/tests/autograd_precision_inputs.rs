#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Result, Tensor,
    autograd::{
        LossScaler, MixedPrecision, autocast, grad, grad_wrt, hessian, hessian_many, hvp, jacfwd,
        jacrev, jvp, linearize, vjp,
    },
};

const CPU: Device = Device::Cpu;
const LOW: [DType; 2] = [DType::F16, DType::BF16];

fn check(t: &Tensor, expected: &[f32]) -> Result<()> {
    assert_eq!(t.dtype(), DType::F32);
    assert_eq!(t.to_vec::<f32>()?, expected);
    Ok(())
}

fn energy(x: &Tensor) -> Result<Tensor> {
    assert_eq!(x.dtype(), DType::F32);
    x.square()?.sum_all()
}

#[test]
fn autocast_promotes_only_selected_parameters_and_preserves_history() -> Result<()> {
    for dtype in LOW {
        let policy = MixedPrecision::new(dtype)?;
        let x = Tensor::from_slice(&[1f32, 2., 3., 4.], [2, 2], &CPU)?
            .to_dtype(dtype)?
            .t()?;
        let promoted = policy.promote_input(&x)?;
        check(&promoted, &[1., 3., 2., 4.])?;
        assert!(promoted.is_contiguous() && !promoted.requires_grad());
        assert!(grad(energy)(&x).is_err());
        assert!(
            policy
                .promote_input(&Tensor::ones(1, DType::I64, &CPU)?)
                .is_err()
        );
        let master = policy.master_parameter(&x)?;
        assert_eq!(policy.promote_input(&master)?.id(), master.id());
        let y = Tensor::full(3f64, (), &CPU)?;
        assert_eq!(policy.promote_input(&y)?.id(), y.id());
        let (_, pull) = autocast(policy, || -> Result<_> {
            let selected = grad_wrt(
                |p| {
                    assert_eq!(p[0].dtype(), dtype);
                    assert_eq!(p[1].dtype(), DType::F32);
                    p[1].mul(&p[0])?.sum_all()
                },
                [1],
            )?(&[x.clone(), x.clone()])?;
            check(&selected[0], &[1., 3., 2., 4.])?;
            check(
                &grad(|t| energy(&policy.promote_input(t)?))(&x)?,
                &[2., 6., 4., 8.],
            )?;
            assert_eq!(grad(Tensor::square)(&y)?.dtype(), DType::F64);
            vjp(energy, &x)
        })?;
        check(
            &pull.apply(&Tensor::full(0.5f32, (), &CPU)?)?,
            &[1., 3., 2., 4.],
        )?;
        assert!(!x.requires_grad() && x.grad()?.is_none() && master.grad()?.is_none());
    }
    Ok(())
}

#[test]
fn f32_tangent_space_survives_scope_exit_and_sets_dense_budget() -> Result<()> {
    for dtype in LOW {
        let policy = MixedPrecision::new(dtype)?;
        let x = Tensor::from_slice(&[2f32, -3.], 2, &CPU)?.to_dtype(dtype)?;
        let v = Tensor::from_slice(&[1f32, 2.], 2, &CPU)?;
        let (_, push) = autocast(policy, || -> Result<_> {
            let (y, dy) = jvp(energy, &x, &v)?;
            check(&y, &[13.])?;
            check(&dy, &[-8.])?;
            assert!(jvp(energy, &x, &x).is_err());
            check(&hvp(energy, &x, &v)?, &[2., 4.])?;
            assert!(hvp(energy, &x, &x).is_err());
            check(&jacrev(Tensor::square)(&x)?, &[4., 0., 0., -6.])?;
            check(&jacfwd(Tensor::square)(&x)?, &[4., 0., 0., -6.])?;
            check(&hessian(energy)(&x)?, &[2., 0., 0., 2.])?;
            assert!(
                hessian_many(
                    |_| panic!("budget must reject before tracing"),
                    std::slice::from_ref(&x),
                    2,
                    15
                )
                .is_err()
            );
            let empty = x.narrow(0, 0, 0)?;
            check(&jacrev(Tensor::square)(&empty)?, &[])?;
            let z = Tensor::full(2f32, (), &CPU)?.to_dtype(dtype)?;
            check(&grad(grad(grad(|t| t.square()?.mul(t))))(&z)?, &[6.])?;
            linearize(energy, &x)
        })?;
        assert_eq!(push.input_specs()[0].dtype, DType::F32);
        check(&push.apply_one(&v)?, &[-8.])?;
        check(&push.verified()?.apply(&[v])?[0], &[-8.])?;
        assert!(push.apply_one(&x).is_err());
    }
    Ok(())
}

#[test]
fn master_gradient_accumulates_in_f32_and_scaler_skips_overflow() -> Result<()> {
    for dtype in LOW {
        let policy = MixedPrecision::new(dtype)?;
        let x = Tensor::ones((), dtype, &CPU)?;
        let master = policy.master_parameter(&x)?;
        let mut scaler = LossScaler::dynamic(8., 2., 0.5, 1)?;
        autocast(policy, || -> Result<()> {
            scaler
                .scale(&master.broadcast_as(4096)?.sum_all()?)?
                .backward()?;
            scaler.scale(&master)?.backward()?;
            Ok(())
        })?;
        let snapshot = master.grad()?.unwrap();
        check(&snapshot, &[32776.])?;
        assert!(scaler.step(&[snapshot], |g| check(&g[0], &[4097.]))?);
        assert_eq!(scaler.get_scale(), 16.);
        let bad = Tensor::full(f32::INFINITY, (), &CPU)?.to_dtype(dtype)?;
        let g = autocast(policy, || grad(|t| scaler.scale(&energy(t)?))(&bad))?;
        assert!(!scaler.step(&[g], |_| panic!("overflow must skip"))?);
        assert_eq!(scaler.get_scale(), 8.);
        check(&master.grad()?.unwrap(), &[32776.])?;
        assert!(x.grad()?.is_none());
    }
    Ok(())
}
