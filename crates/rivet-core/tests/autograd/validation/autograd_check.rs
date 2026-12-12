#![cfg(feature = "autograd")]
use rivet_core::{
    DType, Device, Result, Tensor,
    autograd::{
        CustomVjp, GradCheckOptions, NonSmooth, TransformError, custom_vjp, gradcheck,
        gradgradcheck, is_grad_enabled, no_grad, try_gradcheck, try_gradgradcheck,
    },
};

const CPU: Device = Device::Cpu;

fn mapping(p: &[Tensor]) -> Result<Vec<Tensor>> {
    Ok(vec![
        p[0].broadcast_mul(&p[1])?.sin()?,
        p[0].sum_all()?.add(&p[1].sum_all()?)?,
    ])
}

#[test]
fn directional_and_coordinate_projections_preserve_leaf_slots() -> Result<()> {
    let a = Tensor::from_slice(&[0.5f64, -0.7], [2, 1], &CPU)?.require_grad()?;
    a.sum_all()?.backward()?;
    let old = a.grad()?.unwrap();
    let inputs = [a.clone(), Tensor::from_slice(&[0.1f64, 0.6, 0.4], 3, &CPU)?];
    let directions = [
        Tensor::ones([2, 1], DType::F64, &CPU)?,
        Tensor::full(0.5f64, 3, &CPU)?,
    ];
    let seeds = [
        Tensor::arange(1f64, 7., &CPU)?.reshape([3, 2])?.t()?,
        Tensor::full(-0.2f64, (), &CPU)?,
    ];
    for step in [1e-5, 1e-6] {
        let opts = GradCheckOptions {
            step,
            ..Default::default()
        };
        assert!(gradcheck(mapping, &inputs, &directions, &seeds, opts)?);
        assert!(gradgradcheck(mapping, &inputs, &directions, &seeds, opts)?);
    }
    assert!(gradcheck(mapping, &inputs, &[], &[], Default::default())?);
    assert!(gradgradcheck(
        mapping,
        &inputs,
        &[],
        &[],
        Default::default()
    )?);
    assert_eq!(a.grad()?.unwrap().id(), old.id());
    Ok(())
}

#[test]
fn corner_policies_and_invalid_configuration() -> Result<()> {
    let x = [Tensor::full(0f64, (), &CPU)?];
    let abs = |p: &[Tensor]| Ok(vec![p[0].abs()?]);
    let relu = |p: &[Tensor]| Ok(vec![p[0].relu()?]);
    let mut opts = GradCheckOptions::default();
    assert!(!gradcheck(abs, &x, &[], &[], opts)?);
    opts.nonsmooth = NonSmooth::Central;
    assert!(gradcheck(abs, &x, &[], &[], opts)?);
    assert!(!gradcheck(relu, &x, &[], &[], opts)?);
    opts.nonsmooth = NonSmooth::Subgradient;
    assert!(gradcheck(relu, &x, &[], &[], opts)?);
    for step in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(gradcheck(abs, &x, &[], &[], GradCheckOptions { step, ..opts }).is_err());
    }
    assert!(gradcheck(abs, &x, &[Tensor::ones(1, DType::F64, &CPU)?], &[], opts).is_err());
    assert!(!gradcheck(|p| Ok(vec![p[0].log()?]), &x, &[], &[], opts)?);
    Ok(())
}

struct BadRule {
    detach_seed: bool,
}
impl CustomVjp for BadRule {
    type Saved = Tensor;
    fn forward(&self, p: &[Tensor]) -> Result<(Vec<Tensor>, Self::Saved)> {
        Ok((vec![p[0].square()?], p[0].clone()))
    }
    fn backward(&self, x: &Tensor, g: &[Tensor]) -> Result<Vec<Option<Tensor>>> {
        let dx = if self.detach_seed {
            x.mul(&g[0].detach())?.mul_scalar(2f64)?
        } else {
            x.mul(&g[0])?.mul_scalar(3f64)?
        };
        Ok(vec![Some(dx)])
    }
    fn supports_higher_order(&self) -> bool {
        true
    }
}

#[test]
fn incorrect_vjp_and_detached_seed_are_detected() -> Result<()> {
    let x = [Tensor::full(1.5f64, (), &CPU)?];
    let wrong = |p: &[Tensor]| custom_vjp(BadRule { detach_seed: false }, p);
    let cut = |p: &[Tensor]| custom_vjp(BadRule { detach_seed: true }, p);
    assert!(!gradcheck(wrong, &x, &[], &[], Default::default())?);
    assert!(gradcheck(cut, &x, &[], &[], Default::default())?);
    assert!(!gradgradcheck(cut, &x, &[], &[], Default::default())?);
    Ok(())
}

#[test]
fn callback_failure_during_perturbation_preserves_mode() -> Result<()> {
    let x = [Tensor::full(1f64, (), &CPU)?];
    let calls = std::cell::Cell::new(0);
    no_grad(|| {
        let result = try_gradcheck(
            |p| {
                calls.set(calls.get() + 1);
                if calls.get() > 1 {
                    Err("perturbed")
                } else {
                    Ok(p.to_vec())
                }
            },
            &x,
            &[],
            &[],
            Default::default(),
        );
        assert!(matches!(result, Err(TransformError::Callback("perturbed"))));
        let result = try_gradgradcheck(|_| Err(12u8), &x, &[], &[], Default::default());
        assert!(matches!(result, Err(TransformError::Callback(12))));
        assert!(!is_grad_enabled());
    });
    assert!(is_grad_enabled());
    Ok(())
}
