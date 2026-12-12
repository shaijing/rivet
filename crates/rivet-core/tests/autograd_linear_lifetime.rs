#![cfg(feature = "autograd")]

use rivet_core::{
    Device, Error, Result, Tensor,
    autograd::{AutogradErrorKind, TensorSpec, linearize, make_ir, vjp},
};
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Barrier,
        atomic::{AtomicBool, Ordering},
    },
    thread,
};

fn scalar(value: f64) -> Result<Tensor> {
    Tensor::full(value, (), &Device::Cpu)
}

#[test]
fn reused_program_and_transposes_release_their_own_environments() -> Result<()> {
    let x = scalar(2.)?;
    let z = scalar(-5.)?;
    let old = x.weak_storage();
    let new = z.weak_storage();
    let pair = make_ir(|a| Ok(vec![a[0].square()?]), &[TensorSpec::of(&x)])?.linearize()?;
    let (_, first) = pair.run(&[x])?;
    let (_, second) = pair.run(&[z])?;
    let adjoint = first.transpose()?;
    let direction = [scalar(3.)?];
    let eval = |y: Vec<Tensor>| y[0].to_scalar::<f64>();
    assert_eq!(eval(first.apply(&direction)?)?, 12.);
    assert_eq!(eval(second.apply(&direction)?)?, -30.);
    assert_eq!(eval(first.apply_once(&direction)?)?, 12.);
    assert!(old.upgrade().is_some());
    assert_eq!(eval(adjoint.apply_once(&direction)?)?, 12.);
    assert!(old.upgrade().is_none());
    assert!(new.upgrade().is_some());
    drop(second);
    assert!(new.upgrade().is_none());
    // The reusable program remains alive after both environments disappear.
    let (_, third) = pair.run(&[scalar(7.)?])?;
    assert_eq!(eval(third.apply_once(&direction)?)?, 42.);
    Ok(())
}

#[test]
fn two_residual_views_block_writes_and_pin_one_backing_store() -> Result<()> {
    let data = Tensor::from_slice(&[9., 2., 3., 11., 13., 15.], 6, &Device::Cpu)?;
    let views = [data.narrow(0, 1, 2)?, data.narrow(0, 2, 2)?];
    let pair = make_ir(
        |a| Ok(vec![a[0].mul(&a[1])?]),
        &views.each_ref().map(TensorSpec::of),
    )?
    .linearize()?;
    let (_, map) = pair.run(&views)?;
    drop(views);
    assert_eq!(map.residuals().len(), 2);
    assert_eq!(map.residual_bytes(), 6 * size_of::<f64>());
    let data = data.try_into_exclusive().unwrap_err();
    let alias = map.residuals()[0].clone();
    assert!(alias.try_into_exclusive().is_err());
    let d = Tensor::full(1f64, 2, &Device::Cpu)?;
    let y = map.apply_once(&[d.clone(), d])?;
    assert_eq!(y[0].to_vec::<f64>()?, [5., 14.]);
    assert!(data.try_into_exclusive().is_ok());
    Ok(())
}

#[test]
fn simultaneous_cotangents_keep_disjoint_workspaces_after_seed_failure() -> Result<()> {
    let x = scalar(3.)?;
    let p = make_ir(
        |a| {
            let y = a[0].square()?;
            Ok(vec![y.clone(), y])
        },
        &[TensorSpec::of(&x)],
    )?;
    let (_, map) = p.linearize()?.run(&[x])?;
    let adjoint = map.transpose()?;
    let bad = [scalar(1.)?, Tensor::full(2f64, 1, &Device::Cpu)?];
    assert!(
        matches!(adjoint.apply(&bad),Err(Error::Autograd(e)) if e.kind==AutogradErrorKind::SeedMismatch)
    );
    assert!(adjoint.clone().apply_once(&bad).is_err());
    let barrier = Barrier::new(8);
    let results = thread::scope(|scope| {
        let handles = (-4..4)
            .map(|i| {
                let (adjoint, barrier) = (&adjoint, &barrier);
                scope.spawn(move || {
                    let seed = scalar(f64::from(i)).unwrap();
                    barrier.wait();
                    adjoint.apply(&[seed.clone(), seed]).unwrap()
                })
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });
    for (i, y) in (-4..4).zip(results) {
        assert_eq!(y[0].to_scalar::<f64>()?, 12. * f64::from(i));
    }
    assert_eq!(
        adjoint.apply_once(&[scalar(4.)?, scalar(-3.)?])?[0].to_scalar::<f64>()?,
        6.
    );
    Ok(())
}

#[test]
fn panic_mid_pullback_discards_partial_cotangents_then_allows_retry() -> Result<()> {
    let x = scalar(2.)?.require_grad()?;
    let (_, pull) = vjp(
        |a| {
            let y = a.square()?;
            let first = AtomicBool::new(true);
            y.register_hook(move |_| {
                if first.swap(false, Ordering::Relaxed) {
                    panic!("interrupt an active pullback");
                }
                Ok(None)
            })?;
            y.add(a)
        },
        &x,
    )?;
    let seed = scalar(17.)?;
    assert!(catch_unwind(AssertUnwindSafe(|| pull.apply(&seed))).is_err());
    assert!(x.grad()?.is_none());
    assert_eq!(pull.apply(&scalar(-2.)?)?.to_scalar::<f64>()?, -10.);
    assert_eq!(pull.apply_once(&scalar(3.)?)?.to_scalar::<f64>()?, 15.);
    assert!(x.grad()?.is_none());
    Ok(())
}

#[test]
fn deep_tape_and_frozen_transpose_drop_without_retaining_the_input() -> Result<()> {
    let x = scalar(2.)?;
    let weak = x.weak_storage();
    let (_, push) = linearize(
        |a| {
            let mut y = a.square()?;
            for _ in 0..20_000 {
                y = y.add(a)?;
            }
            Ok(y)
        },
        &x,
    )?;
    let adjoint = push.verified()?.transpose()?;
    drop(push);
    drop(x);
    assert!(weak.upgrade().is_some());
    assert_eq!(
        adjoint.apply_once(&[scalar(1.)?])?[0].to_scalar::<f64>()?,
        20_004.
    );
    assert!(weak.upgrade().is_none());
    Ok(())
}
