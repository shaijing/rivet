#![cfg(feature = "autograd")]
use rivet_core::{
    Device, Error, Result, Tensor,
    autograd::{
        AutogradErrorKind, ParallelGuard, ParallelOptions, backward_many, detect_anomaly, grad,
        parallel_backward, vjp_many,
    },
};
use std::collections::HashSet;
use std::sync::{Arc, Mutex};

fn scalar(v: f64) -> Result<Tensor> {
    Tensor::full(v, (), &Device::Cpu)
}
fn options(workers: usize) -> ParallelOptions {
    ParallelOptions {
        workers,
        deterministic: true,
    }
}

#[test]
fn stable_order_with_shared_leaves_ancestors_and_cancellation() -> Result<()> {
    let x = scalar(2.)?.require_grad()?;
    let z = x.square()?;
    z.retain_grad()?;
    let y = z.square()?;
    let roots = [y.clone(), z.clone(), y, x.clone()];
    let seeds = (1..=4)
        .map(|i| scalar(i as f64).map(Some))
        .collect::<Result<Vec<_>>>()?;
    for workers in [1, 2, 4] {
        parallel_backward(options(workers), || {
            rivet_core::autograd::backward_many_retain(&roots, &seeds)
        })?;
    }
    let saved = x.grad()?.unwrap();
    assert_eq!(saved.to_scalar::<f64>()?, 420.);
    assert_eq!(z.grad()?.unwrap().to_scalar::<f64>()?, 102.);
    let callback = z.register_hook(|_| Err(Error::StorageOutOfBounds))?;
    assert!(parallel_backward(options(2), || backward_many(&roots, &seeds)).is_err());
    assert!(callback.remove()?);
    assert_eq!(x.grad()?.unwrap().id(), saved.id());
    assert_eq!(z.grad()?.unwrap().to_scalar::<f64>()?, 102.);
    let bad = x.sub(&x)?.log()?;
    let failure =
        detect_anomaly(|| parallel_backward(options(2), || backward_many(&[bad, z.clone()], &[])));
    assert!(matches!(failure,Err(Error::Autograd(e)) if e.kind==AutogradErrorKind::Anomaly));
    assert_eq!(x.grad()?.unwrap().id(), saved.id());
    assert!(ParallelGuard::new(options(0)).is_err());
    Ok(())
}

#[test]
fn independent_jobs_execute_on_pool_and_restore_after_worker_panic() -> Result<()> {
    let x = scalar(2.)?.require_grad()?;
    let roots = (0..32)
        .map(|i| x.mul_scalar(i as f64))
        .collect::<Result<Vec<_>>>()?;
    let ids = Arc::new(Mutex::new(HashSet::new()));
    for root in &roots {
        let seen = ids.clone();
        root.register_hook(move |_| {
            seen.lock().unwrap().insert(std::thread::current().id());
            std::thread::sleep(std::time::Duration::from_millis(2));
            Ok(None)
        })?;
    }
    let _scope = ParallelGuard::new(options(4))?;
    let fail = roots[0].register_hook(|_| panic!("interrupted worker"))?;
    let result =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| backward_many(&roots, &[])));
    assert!(result.is_err() && x.grad()?.is_none());
    assert!(fail.remove()?);
    backward_many(&roots, &[])?;
    assert_eq!(x.grad()?.unwrap().to_scalar::<f64>()?, 496.);
    let seen = ids.lock().unwrap();
    assert!(!seen.contains(&std::thread::current().id()));
    assert!((2..=4).contains(&seen.len()));
    Ok(())
}

#[test]
fn repeated_plans_preserve_serial_rounding_with_uneven_dependency_depths() -> Result<()> {
    let x = scalar(1.)?;
    let (_, pb) = vjp_many(
        |p| {
            let a = &p[0];
            let b = a.square()?;
            Ok(vec![
                a.mul_scalar(1e20f64)?,
                b.mul_scalar(2f64)?,
                b.square()?.mul_scalar(-2.5e19f64)?,
                a.clone(),
                b,
            ])
        },
        std::slice::from_ref(&x),
    )?;
    let seeds = vec![x.clone(); 5];
    let serial = pb.apply(&seeds)?[0].to_scalar::<f64>()?;
    for workers in [2, 4, 8] {
        let _guard = ParallelGuard::new(options(workers))?;
        for _ in 0..8 {
            assert_eq!(
                pb.apply(&seeds)?[0].to_scalar::<f64>()?.to_bits(),
                serial.to_bits()
            );
        }
        let hv = grad(grad(|t| t.square()?.add(&t.mul_scalar(2f64)?.square()?)))(&x)?;
        assert_eq!(hv.to_scalar::<f64>()?, 10.);
    }
    Ok(())
}
