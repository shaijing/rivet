#![cfg(feature = "autograd")]
use rivet_core::{
    Device, Error, Result, Tensor,
    autograd::{
        AutogradErrorKind, grad_with_aux, grad_wrt_with_aux, is_grad_enabled, no_grad,
        value_and_grad_with_aux, value_and_grad_wrt_with_aux,
    },
};
use std::{cell::Cell, collections::BTreeMap};

#[test]
fn only_the_primary_loss_is_seeded_and_aux_does_not_retain_the_graph() -> Result<()> {
    let x = Tensor::from_slice(&[2f64, -3.], 2, &Device::Cpu)?.require_grad()?;
    let storage = x.weak_storage();
    let calls = Cell::new(0);
    let evaluate = value_and_grad_with_aux(|t| {
        calls.set(calls.get() + 1);
        let prediction = t.square()?;
        let summary = BTreeMap::from([(
            "diagnostics".to_string(),
            vec![Some(prediction.mul_scalar(100f64)?), None],
        )]);
        Ok((
            prediction.sum_all()?,
            (prediction, summary, ("sample", 5usize)),
        ))
    });
    let ((loss, (y, summary, label)), dx) = evaluate(&x)?;
    assert_eq!(calls.get(), 1);
    assert_eq!(loss.to_scalar::<f64>()?, 13.);
    assert_eq!(dx.to_vec::<f64>()?, [4., -6.]);
    assert_eq!(label, ("sample", 5));
    assert!(x.grad()?.is_none());
    drop(x);
    assert!(storage.upgrade().is_none());
    assert!(!y.requires_grad());
    assert_eq!(y.to_vec::<f64>()?, [4., 9.]);
    assert_eq!(
        summary["diagnostics"][0]
            .as_ref()
            .unwrap()
            .to_vec::<f64>()?,
        [400., 900.]
    );
    Ok(())
}

#[test]
fn multiple_positions_aliases_and_unused_inputs() -> Result<()> {
    let x = Tensor::full(2f32, (), &Device::Cpu)?.require_grad()?;
    let f = |p: &[Tensor]| {
        let loss = p[0].mul_scalar(3f32)?;
        Ok((loss.clone(), [loss, p[1].square()?]))
    };
    let inputs = [x.clone(), x.clone()];
    let ((loss, aux), grads) = value_and_grad_wrt_with_aux(f, [1, 0])?(&inputs)?;
    assert_eq!(loss.to_scalar::<f32>()?, 6.);
    assert!(loss.same_storage(&aux[0]));
    assert!(aux.iter().all(|t| !t.requires_grad()));
    assert_eq!(grads[0].to_scalar::<f32>()?, 0.);
    assert_eq!(grads[1].to_scalar::<f32>()?, 3.);
    let (grads, aux) = grad_wrt_with_aux(f, [0, 1])?(&inputs)?;
    assert_eq!(grads[0].to_scalar::<f32>()?, 3.);
    assert_eq!(grads[1].to_scalar::<f32>()?, 0.);
    assert_eq!(aux[1].to_scalar::<f32>()?, 4.);
    assert!(x.grad()?.is_none());
    Ok(())
}

#[test]
fn auxiliary_result_cannot_supply_a_missing_scalar_loss() -> Result<()> {
    let x = Tensor::full(3f64, 2, &Device::Cpu)?;
    let bad = grad_with_aux(|t| Ok((t.square()?, t.sum_all()?)));
    assert!(matches!(bad(&x),Err(Error::Autograd(e)) if e.kind==AutogradErrorKind::SeedMismatch));
    let good = grad_with_aux(|t| Ok((t.sum_all()?, t.clone())));
    let (dx, aux) = no_grad(|| good(&x))?;
    assert!(is_grad_enabled());
    assert_eq!(dx.to_vec::<f64>()?, [1., 1.]);
    assert!(!aux.requires_grad() && x.same_storage(&aux));
    Ok(())
}
