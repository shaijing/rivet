#![cfg(feature = "autograd")]

use rivet_core::{
    Device, Error, Result, Tensor,
    autograd::{AutogradErrorKind, backward_many, backward_retain, vjp},
};
use std::sync::{Arc, Barrier};
fn scalar(x: f64) -> Result<Tensor> {
    Tensor::full(x, (), &Device::Cpu)
}
fn consumed(result: Result<()>) {
    assert!(matches!(result,Err(Error::Autograd(e)) if e.kind==AutogradErrorKind::Consumed));
}
#[test]
fn commit_consumes_exactly_the_output_record() -> Result<()> {
    let x = scalar(2.)?.require_grad()?;
    let z = x.square()?;
    let y = z.mul(&x)?;
    let alias = y.clone();
    let sibling = z.add(&x)?;
    let (_, pb) = vjp(|t| t.square()?.mul(t), &x)?;
    y.backward()?;
    consumed(alias.backward());
    consumed(backward_retain(&alias, None));
    assert_eq!(x.grad()?.unwrap().to_scalar::<f64>()?, 12.);
    sibling.backward()?;
    z.backward()?;
    assert_eq!(x.grad()?.unwrap().to_scalar::<f64>()?, 21.);
    for _ in 0..2 {
        assert_eq!(pb.apply_scalar()?.to_scalar::<f64>()?, 12.);
    }
    let old = x.grad()?.unwrap();
    x.zero_grad()?;
    consumed(y.backward());
    assert!(x.grad()?.is_none());
    assert_eq!(old.to_scalar::<f64>()?, 21.);
    x.square()?.mul(&x)?.backward()?;
    assert_eq!(x.grad()?.unwrap().to_scalar::<f64>()?, 12.);
    Ok(())
}

#[test]
fn failed_many_rolls_back_earlier_root_reservations() -> Result<()> {
    let x = scalar(2.)?.require_grad()?;
    let a = x.square()?;
    let b = x.mul_scalar(3f64)?;
    b.backward()?;
    consumed(backward_many(&[a.clone(), b], &[]));
    assert_eq!(x.grad()?.unwrap().to_scalar::<f64>()?, 3.);
    let c = x.add(&x)?;
    let roots = [a.clone(), c.clone(), a.clone()];
    let bad = Tensor::from_slice(&[1f64], 1, &Device::Cpu)?;
    assert!(
        matches!(backward_many(&roots,&[None,None,Some(bad)]),Err(Error::Autograd(e)) if e.kind==AutogradErrorKind::SeedMismatch)
    );
    assert_eq!(x.grad()?.unwrap().to_scalar::<f64>()?, 3.);
    backward_many(&roots, &[])?;
    assert_eq!(x.grad()?.unwrap().to_scalar::<f64>()?, 13.);
    consumed(a.backward());
    consumed(c.backward());
    Ok(())
}

#[test]
fn simultaneous_consumers_cannot_both_publish() -> Result<()> {
    let x = scalar(3.)?.require_grad()?;
    let y = x.square()?;
    let sync = Arc::new(Barrier::new(2));
    let worker = sync.clone();
    y.register_hook(move |_| {
        worker.wait();
        worker.wait();
        Ok(None)
    })?;
    std::thread::scope(|s| {
        let job = s.spawn(|| y.backward());
        sync.wait();
        let second = y.backward();
        sync.wait();
        job.join().unwrap()?;
        assert!(
            matches!(second,Err(Error::Autograd(e)) if e.kind==AutogradErrorKind::BackwardInProgress)
        );
        Ok::<_, Error>(())
    })?;
    consumed(y.backward());
    assert_eq!(x.grad()?.unwrap().to_scalar::<f64>()?, 6.);
    Ok(())
}
