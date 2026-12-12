#![cfg(feature = "autograd")]
use rivet_core::{
    Device, Error, Result, Tensor,
    autograd::{
        AutogradErrorKind, GradOptions, ParallelOptions, UnusedGrad, checkpoint, grad, gradients,
        gradients_with_graph, no_grad, parallel_backward,
    },
};
use std::slice::from_ref;

fn leaf(v: f64) -> Result<Tensor> {
    Tensor::full(v, (), &Device::Cpu)?.require_grad()
}

fn query(y: &Tensor, x: &Tensor) -> Result<Tensor> {
    Ok(
        gradients_with_graph(from_ref(y), from_ref(x), &[], GradOptions::default())?
            .remove(0)
            .unwrap(),
    )
}

fn value(x: &Tensor) -> Result<f64> {
    x.detach().to_scalar()
}

#[test]
fn saved_outputs_repeated_recording_and_leaf_publication() -> Result<()> {
    let x = leaf(2.)?;
    let y = x.square()?.square()?;
    let d = no_grad(|| query(&y, &x))?;
    assert_eq!(value(&d)?, 32.);
    let d2 = query(&d, &x)?;
    assert_eq!(value(&d2)?, 48.);
    assert_eq!(value(&query(&query(&d2, &x)?, &x)?)?, 24.);
    assert!(x.grad()?.is_none());
    y.backward()?;
    assert_eq!(value(&query(&y, &x)?)?, 32.);
    assert!(matches!(y.backward(),Err(Error::Autograd(e)) if e.kind==AutogradErrorKind::Consumed));
    d.backward()?;
    let slot = x.grad()?.unwrap();
    assert!(!slot.requires_grad());
    assert_eq!(value(&slot)?, 80.);
    let exp = x.exp()?;
    let weak = exp.weak_storage();
    let dx = query(&exp, &x)?;
    drop(exp);
    assert_eq!(value(&query(&dx, &x)?)?, 2f64.exp());
    drop(dx);
    assert!(weak.upgrade().is_none());
    Ok(())
}

#[test]
fn seed_and_unrequested_operands_keep_their_original_edges() -> Result<()> {
    let x = leaf(2.)?;
    let z = leaf(3.)?;
    let w = leaf(5.)?;
    let mid = x.square()?;
    let y = mid.mul(&z)?;
    let dx = gradients_with_graph(
        &[y.clone(), y],
        &[x.clone(), mid, x.clone()],
        &[Some(w.clone()), None],
        GradOptions::default(),
    )?;
    assert_eq!(dx[0].as_ref().unwrap().id(), dx[2].as_ref().unwrap().id());
    assert_eq!(value(dx[1].as_ref().unwrap())?, 18.);
    let partials = gradients(
        from_ref(dx[0].as_ref().unwrap()),
        &[x, z, w],
        &[],
        GradOptions::default(),
    )?;
    for (actual, expected) in partials.into_iter().zip([36., 24., 12.]) {
        let t = actual.unwrap();
        assert!(!t.requires_grad());
        assert_eq!(value(&t)?, expected);
    }
    Ok(())
}

#[test]
fn outer_transform_and_parallel_workers_preserve_derivatives() -> Result<()> {
    let x = leaf(2.)?;
    parallel_backward(
        ParallelOptions {
            workers: 3,
            deterministic: true,
        },
        || {
            let derivative = grad(|t: &Tensor| query(&t.square()?.add(&t.square()?.mul(t)?)?, t));
            assert_eq!(value(&derivative(&x)?)?, 14.);
            let y = x.square()?.add(&x.square()?.mul(&x)?)?;
            let dx = query(&y, &x)?;
            assert_eq!(value(&query(&dx, &x)?)?, 14.);
            let hook = leaf(3.)?;
            let coefficient = hook.clone();
            y.register_hook(move |g| Ok(Some(g.mul(&coefficient)?)))?;
            assert_eq!(value(&query(&query(&y, &x)?, &hook)?)?, 16.);
            assert!(!y.gradients()?.get(&x).unwrap().requires_grad());
            Ok(())
        },
    )
}

#[test]
fn validation_and_unavailable_replay_leave_roots_usable() -> Result<()> {
    let x = leaf(2.)?;
    let z = leaf(4.)?;
    let y = x.square()?;
    let run = |inputs: &[Tensor], seeds: &[Option<Tensor>], unused| {
        gradients_with_graph(from_ref(&y), inputs, seeds, GradOptions { unused })
    };
    assert!(run(&[], &[], UnusedGrad::None).is_err());
    assert!(run(from_ref(&x), &[None, None], UnusedGrad::None).is_err());
    assert!(
        run(
            from_ref(&x),
            &[Some(Tensor::full(1f32, (), &Device::Cpu)?)],
            UnusedGrad::None
        )
        .is_err()
    );
    assert!(run(from_ref(&z), &[], UnusedGrad::None)?[0].is_none());
    assert_eq!(
        value(
            run(from_ref(&z), &[], UnusedGrad::Zero)?[0]
                .as_ref()
                .unwrap()
        )?,
        0.
    );
    let replay = checkpoint(Tensor::square, &x)?;
    assert!(
        matches!(query(&replay,&x),Err(Error::Autograd(e)) if e.kind==AutogradErrorKind::HigherOrderUnsupported)
    );
    assert_eq!(value(&query(&y, &x)?)?, 4.);
    replay.backward()?;
    Ok(())
}

#[test]
fn escaped_arguments_are_rejected_and_outer_seed_survives() -> Result<()> {
    let x = leaf(2.)?;
    let y = x.square()?;
    let mut escaped = None;
    let (_, pull) = rivet_core::autograd::vjp(
        |t| {
            escaped = Some(t.clone());
            t.square()
        },
        &x,
    )?;
    let stale = escaped.unwrap();
    let seeded = |seed: &Tensor| {
        Ok(gradients_with_graph(
            from_ref(&y),
            from_ref(&x),
            &[Some(seed.clone())],
            GradOptions::default(),
        )?
        .remove(0)
        .unwrap())
    };
    for result in [query(&stale, &x), query(&y, &stale), seeded(&stale)] {
        assert!(
            matches!(result, Err(Error::Autograd(e)) if e.kind == AutogradErrorKind::HigherOrderUnsupported)
        );
    }
    assert_eq!(value(&grad(seeded)(&x)?)?, 4.);
    assert_eq!(value(&pull.apply_scalar()?)?, 4.);
    Ok(())
}
