#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Error, Generator, Result, Tensor,
    autograd::{
        CheckpointPolicy, CheckpointStage, checkpoint, checkpoint_sequential, grad,
        is_grad_enabled, vjp,
    },
};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering::Relaxed},
};

const CPU: Device = Device::Cpu;

#[test]
fn rematerialization_releases_interiors_and_replays_per_traversal() -> Result<()> {
    let x = Tensor::full(2f64, (), &CPU)?.require_grad()?;
    let calls = Arc::new(AtomicUsize::new(0));
    let saved = Arc::new(Mutex::new(None));
    let c = calls.clone();
    let observed = saved.clone();
    let y = checkpoint(
        move |t| {
            let count = c.fetch_add(1, Relaxed);
            assert_eq!(is_grad_enabled(), count != 0);
            let inner = t.square()?;
            *observed.lock().unwrap() = Some(inner.weak_storage());
            inner.square()
        },
        &x,
    )?;
    assert_eq!(calls.load(Relaxed), 1);
    assert!(saved.lock().unwrap().as_ref().unwrap().upgrade().is_none());
    for _ in 0..2 {
        let map = y.gradients()?;
        assert_eq!(map.get(&x).unwrap().to_scalar::<f64>()?, 32.);
        assert!(saved.lock().unwrap().as_ref().unwrap().upgrade().is_none());
    }
    assert_eq!(calls.load(Relaxed), 3);
    assert!(x.grad()?.is_none());
    Ok(())
}

#[test]
fn identity_alias_and_nested_derivatives_preserve_dependencies() -> Result<()> {
    let x = Tensor::full(2f64, (), &CPU)?;
    assert_eq!(
        grad(|t| checkpoint(|u| Ok(u.clone()), t))(&x)?.to_scalar::<f64>()?,
        1.
    );
    let second = grad(grad(|t| checkpoint(|u| u.square()?.square(), t)))(&x)?;
    assert_eq!(second.to_scalar::<f64>()?, 48.);
    let leaf = x.require_grad()?;
    let captured = x.require_grad()?;
    let invalid = checkpoint(move |t| t.mul(&captured), &leaf);
    assert!(matches!(invalid,Err(Error::Autograd(e)) if e.op=="checkpoint"));
    let captured = x.require_grad()?;
    assert!(checkpoint(move |_| Ok(captured.clone()), &leaf).is_err());
    assert!(is_grad_enabled() && leaf.grad()?.is_none());
    Ok(())
}

#[test]
fn fixed_and_cost_limited_chains_preserve_values_and_choose_replay() -> Result<()> {
    let x = Tensor::full(1f64, (), &CPU)?.require_grad()?;
    for (policy, expected) in [
        (CheckpointPolicy::Save, [1, 1, 1, 1]),
        (CheckpointPolicy::Fixed(2), [2, 2, 2, 2]),
        (CheckpointPolicy::Cost(2), [2, 2, 1, 2]),
    ] {
        let counts = Arc::new([const { AtomicUsize::new(0) }; 4]);
        let stages = [1, 1, 7, 1]
            .into_iter()
            .enumerate()
            .map(|(index, cost)| {
                let counts = counts.clone();
                CheckpointStage::new(
                    move |t| {
                        counts[index].fetch_add(1, Relaxed);
                        t.affine(2., 1.)
                    },
                    cost,
                )
            })
            .collect::<Vec<_>>();
        let y = checkpoint_sequential(&stages, &x, policy)?;
        assert_eq!(y.detach().to_scalar::<f64>()?, 31.);
        assert_eq!(y.gradients()?.get(&x).unwrap().to_scalar::<f64>()?, 16.);
        for (counter, n) in counts.iter().zip(expected) {
            assert_eq!(counter.load(Relaxed), n);
        }
    }
    assert!(checkpoint_sequential(&[], &x, CheckpointPolicy::Fixed(0)).is_err());
    Ok(())
}

#[test]
fn explicit_stream_replay_is_thread_local_and_does_not_advance_the_owner() -> Result<()> {
    let x = Tensor::ones([3, 4], DType::F64, &CPU)?.t()?;
    let rng = Arc::new(Mutex::new(Generator::new(571)));
    let source = rng.clone();
    let (value, pb) = vjp(
        |t| {
            checkpoint(
                move |x| {
                    let mut guard = source.lock().unwrap();
                    let noise = x.randn_like(&mut guard)?;
                    let a = guard.next_f64();
                    x.mul(&noise)?.mul_scalar(a)
                },
                t,
            )
        },
        &x,
    )?;
    let expected = value.to_vec::<f64>()?;
    let after = rng.lock().unwrap().state();
    std::thread::scope(|scope| {
        let threads = (0..8)
            .map(|_| scope.spawn(|| pb.apply(&x)?.to_vec::<f64>()))
            .collect::<Vec<_>>();
        for thread in threads {
            assert_eq!(thread.join().unwrap().unwrap(), expected);
        }
    });
    assert_eq!(rng.lock().unwrap().state(), after);
    Ok(())
}

#[test]
fn unwind_in_local_reverse_restores_mode_and_leaf_atomicity() -> Result<()> {
    let x = Tensor::full(3f64, (), &CPU)?.require_grad()?;
    x.backward()?;
    let count = AtomicUsize::new(0);
    let y = checkpoint(
        move |t| {
            if count.fetch_add(1, Relaxed) == 1 {
                panic!("interrupted replay");
            }
            t.square()
        },
        &x,
    )?;
    let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| y.backward()));
    assert!(failed.is_err());
    assert_eq!(x.grad()?.unwrap().to_scalar::<f64>()?, 1.);
    assert!(is_grad_enabled());
    y.backward()?;
    assert_eq!(x.grad()?.unwrap().to_scalar::<f64>()?, 7.);
    Ok(())
}
