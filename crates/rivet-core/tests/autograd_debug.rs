#![cfg(feature = "autograd")]

use rivet_core::{
    Device, Error, Result, Tensor,
    autograd::{
        AnomalyGuard, AnomalyOptions, AutogradErrorKind, backward_many, detect_anomaly, grad,
    },
};
use std::sync::{Arc, Mutex};

fn scalar(x: f64) -> Result<Tensor> {
    Tensor::full(x, (), &Device::Cpu)
}

#[test]
fn retain_once_per_backward_and_hook_order() -> Result<()> {
    let x = scalar(2.)?.require_grad()?;
    let t = x.square()?;
    t.retain_grad()?;
    let log = Arc::new(Mutex::new(Vec::new()));
    let events = log.clone();
    let first = t.register_hook(move |g| {
        events.lock().unwrap().push(g.to_scalar::<f64>()?);
        Ok(Some(g.mul_scalar(3f64)?))
    })?;
    let events = log.clone();
    let second = t.register_hook(move |g| {
        events.lock().unwrap().push(g.to_scalar::<f64>()?);
        Ok(None)
    })?;
    let roots = [t.square()?, t.clone()];
    rivet_core::autograd::backward_many_retain(&roots, &[])?;
    assert_eq!(&*log.lock().unwrap(), &[9., 27.]);
    let old = t.grad()?.unwrap();
    assert_eq!(old.to_scalar::<f64>()?, 27.);
    assert_eq!(x.grad()?.unwrap().to_scalar::<f64>()?, 108.);
    assert!(first.remove()? && !first.remove()? && second.remove()?);
    rivet_core::autograd::backward_many_retain(&roots, &[])?;
    assert_eq!(old.to_scalar::<f64>()?, 27.);
    assert_eq!(t.grad()?.unwrap().to_scalar::<f64>()?, 36.);
    t.zero_grad()?;
    assert!(t.grad()?.is_none());
    let failure = x.register_hook(|_| Err(Error::StorageOutOfBounds))?;
    assert!(backward_many(&roots, &[]).is_err());
    assert!(t.grad()?.is_none());
    assert!(failure.remove()?);
    Ok(())
}

#[test]
fn anomaly_captures_source_and_does_not_commit_any_slot() -> Result<()> {
    let x = scalar(0.)?.require_grad()?;
    let y = scalar(1.)?.require_grad()?;
    let roots = detect_anomaly(|| -> Result<_> { Ok([y.square()?, x.log()?]) })?;
    let err = backward_many(&roots, &[]).unwrap_err();
    let Error::Autograd(e) = err else {
        panic!("missing diagnosis")
    };
    assert_eq!(e.kind, AutogradErrorKind::Anomaly);
    assert_eq!(e.op, "log");
    assert!(e.reason.contains("forward") && e.reason.contains("TensorId"));
    assert!(x.grad()?.is_none() && y.grad()?.is_none());
    let _scope = AnomalyGuard::new(AnomalyOptions {
        check_nan: true,
        check_inf: false,
    });
    backward_many(&roots, &[])?;
    assert!(x.grad()?.unwrap().to_scalar::<f64>()?.is_infinite());
    Ok(())
}

#[test]
fn repeated_concurrent_retain_and_recovery_from_callback_panic() -> Result<()> {
    let x = scalar(2.)?.require_grad()?;
    let y = x.square()?;
    y.retain_grad()?;
    let h = y.register_hook(|_| panic!("interrupted hook"))?;
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| y.backward())).is_err());
    assert!(h.remove()?);
    let _observe = y.register_hook(|g| Ok(Some(g.mul_scalar(2f64)?)))?;
    std::thread::scope(|s| {
        for _ in 0..10 {
            s.spawn(|| rivet_core::autograd::backward_retain(&y, None).unwrap());
        }
    });
    assert_eq!(x.grad()?.unwrap().to_scalar::<f64>()?, 80.);
    assert_eq!(y.grad()?.unwrap().to_scalar::<f64>()?, 20.);
    let df = grad(|z| {
        z.register_hook(|g| Ok(Some(g.mul_scalar(2f64)?)))?;
        z.square()
    });
    assert_eq!(grad(df)(&x)?.to_scalar::<f64>()?, 4.);
    Ok(())
}
