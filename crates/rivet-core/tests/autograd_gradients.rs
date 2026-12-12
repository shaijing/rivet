#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Error, Result, Tensor,
    autograd::{
        AutogradErrorKind, GradOptions, Gradients, UnusedGrad, backward_many, grad, gradients,
    },
};

const CPU: Device = Device::Cpu;

fn scalar(x: f64) -> Result<Tensor> {
    Tensor::full(x, (), &CPU)
}

#[test]
fn collection_distinguishes_shared_storage_and_transfers_ownership() -> Result<()> {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Gradients>();
    let x = Tensor::ones([2, 2], DType::F64, &CPU)?;
    let y = x.t()?;
    assert!(x.same_storage(&y));
    assert_ne!(x.id(), y.id());
    let mut values = Gradients::new();
    assert!(values.is_empty() && values.remove(&x).is_none());
    let first = Tensor::from_slice(&[1f64, 2., 3., 4.], [2, 2], &CPU)?.t()?;
    let first_id = first.id();
    values.accumulate(&x, first)?;
    assert!(values.contains(&x.clone()) && !values.contains(&y));
    let snapshot = values.get(&x).unwrap().clone();
    assert_eq!(snapshot.id(), first_id);
    values.accumulate(&x, x.ones_like()?)?;
    assert_eq!(snapshot.to_vec::<f64>()?, [1., 3., 2., 4.]);
    assert_eq!(values.get(&x).unwrap().to_vec::<f64>()?, [2., 4., 3., 5.]);
    let second = y.ones_like()?;
    let weak = second.weak_storage();
    let id = second.id();
    values.accumulate(&y, second)?;
    assert_eq!(values.len(), 2);
    let owned = values.remove(&y).unwrap();
    assert_eq!(owned.id(), id);
    assert!(owned.is_handle_unique());
    drop(owned);
    assert!(weak.upgrade().is_none());
    assert!(values.remove(&y).is_none());
    values.clear();
    assert!(values.is_empty() && values.get(&x).is_none());
    assert_eq!(snapshot.to_vec::<f64>()?, [1., 3., 2., 4.]);
    Ok(())
}

#[test]
fn accumulation_is_checked_atomic_and_differentiable() -> Result<()> {
    let x = Tensor::ones([2, 1], DType::F64, &CPU)?;
    let mut map = Gradients::default();
    map.accumulate(&x, x.ones_like()?)?;
    let id = map.get(&x).unwrap().id();
    for bad in [scalar(3.)?, Tensor::ones([2, 1], DType::F32, &CPU)?] {
        let err = map.accumulate(&x, bad).unwrap_err();
        assert!(
            matches!(err,Error::Autograd(ref e) if e.kind == AutogradErrorKind::SeedMismatch
            && e.op=="Gradients.accumulate" && e.reason.contains("shape [2, 1]") && e.reason.contains("float64"))
        );
        assert_eq!(map.get(&x).unwrap().id(), id);
    }
    let i = Tensor::ones(2, DType::I32, &CPU)?;
    assert!(
        matches!(map.accumulate(&i,i.clone()), Err(Error::Autograd(e)) if e.kind==AutogradErrorKind::BackwardUnsupported)
    );
    assert_eq!(map.len(), 1);
    let key = scalar(0.)?;
    let derivative = grad(|t| {
        let mut gs = Gradients::new();
        gs.accumulate(&key, t.square()?)?;
        gs.accumulate(&key, t.clone())?;
        Ok(gs.remove(&key).unwrap())
    })(&scalar(2.)?)?;
    assert_eq!(derivative.to_scalar::<f64>()?, 5.);
    Ok(())
}

#[test]
fn leaf_queries_do_not_own_the_forward_graph_or_update_slots() -> Result<()> {
    let x = scalar(2.)?.require_grad()?;
    let y = x.detach().require_grad()?;
    x.backward()?;
    let old = x.grad()?.unwrap();
    let inner = x.square()?;
    let loss = inner.add(&y.mul_scalar(3f64)?)?;
    let weak = loss.weak_storage();
    let gs = loss.gradients()?;
    assert_eq!(gs.len(), 2);
    assert_eq!(gs.get(&x).unwrap().to_scalar::<f64>()?, 4.);
    assert_eq!(gs.get(&y).unwrap().to_scalar::<f64>()?, 3.);
    assert!(!gs.contains(&inner));
    assert_eq!(x.grad()?.unwrap().id(), old.id());
    assert!(y.grad()?.is_none());
    drop(loss);
    assert!(weak.upgrade().is_none());
    let gs = x.gradients_with(&scalar(8.)?)?;
    assert_eq!(gs.get(&x).unwrap().to_scalar::<f64>()?, 8.);
    assert_eq!(x.grad()?.unwrap().id(), old.id());
    Ok(())
}

#[test]
fn duplicates_nonleaves_and_unused_targets_keep_requested_order() -> Result<()> {
    let x = scalar(2.)?.require_grad()?;
    let a = x.square()?;
    let y = a.square()?;
    let z = Tensor::ones([3, 0], DType::F64, &CPU)?;
    let inputs = [z.clone(), a.clone(), x.clone(), a.clone(), y.clone()];
    let roots = std::slice::from_ref(&y);
    assert!(matches!(
        gradients(
            roots,
            &inputs,
            &[],
            GradOptions {
                unused: UnusedGrad::Error
            }
        ),
        Err(Error::InvalidArgument { .. })
    ));
    for unused in [UnusedGrad::None, UnusedGrad::Zero] {
        let values = gradients(roots, &inputs, &[], GradOptions { unused })?;
        assert_eq!(values.len(), 5);
        if matches!(unused, UnusedGrad::None) {
            assert!(values[0].is_none());
        } else {
            let zero = values[0].as_ref().unwrap();
            assert_eq!(zero.shape(), z.shape());
            assert_eq!(zero.dtype(), z.dtype());
        }
        for (gradient, expected) in values[1..].iter().zip([8., 32., 8., 1.]) {
            assert_eq!(gradient.as_ref().unwrap().to_scalar::<f64>()?, expected);
        }
    }
    assert!(x.grad()?.is_none() && a.grad()?.is_none());
    Ok(())
}

#[test]
fn repeated_and_ancestral_roots_sum_before_backpropagation() -> Result<()> {
    let a = Tensor::from_slice(&[1f64, 2.], 2, &CPU)?.require_grad()?;
    let b = Tensor::from_slice(&[3f64, -4.], 2, &CPU)?.require_grad()?;
    let u = a.mul(&b)?;
    let v = u.square()?.sum_all()?;
    let roots = [u.clone(), v.clone(), u.clone()];
    let seeds = [
        Some(Tensor::from_slice(&[0.5f64, -2.], 2, &CPU)?),
        Some(scalar(2.)?),
        Some(Tensor::from_slice(&[-0.25f64, 1.], 2, &CPU)?),
    ];
    let inputs = [u.clone(), a.clone(), v.clone(), b.clone(), u.clone()];
    let result = gradients(
        &roots,
        &inputs,
        &seeds,
        GradOptions {
            unused: UnusedGrad::Error,
        },
    )?;
    for (value, expected) in result.iter().zip([
        &[12.25, -33.][..],
        &[36.75, 132.],
        &[2.],
        &[12.25, -66.],
        &[12.25, -33.],
    ]) {
        assert_eq!(value.as_ref().unwrap().to_vec::<f64>()?, expected);
    }
    assert!(a.grad()?.is_none() && b.grad()?.is_none());
    backward_many(&roots, &seeds)?;
    assert_eq!(a.grad()?.unwrap().to_vec::<f64>()?, [36.75, 132.]);
    assert_eq!(b.grad()?.unwrap().to_vec::<f64>()?, [12.25, -66.]);
    let snapshot = a.grad()?.unwrap();
    let mut invalid = seeds;
    invalid[2] = Some(scalar(1.)?);
    assert!(backward_many(&roots, &invalid).is_err());
    assert_eq!(a.grad()?.unwrap().id(), snapshot.id());
    assert_eq!(b.grad()?.unwrap().to_vec::<f64>()?, [12.25, -66.]);
    assert!(u.grad()?.is_none() && v.grad()?.is_none());
    Ok(())
}
