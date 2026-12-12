#![cfg(feature = "autograd")]
use rivet_core::{
    Device, Result, Tensor,
    autograd::{
        ParallelOptions,
        Tangent::{self, *},
        checkpoint, grad, linearize_symbolic_many, parallel_backward,
    },
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

fn scalar(v: f64) -> Result<Tensor> {
    Tensor::full(v, (), &Device::Cpu)
}
fn value(t: &Tangent) -> Result<f64> {
    let Value(x) = t else {
        panic!("expected concrete tangent")
    };
    x.to_scalar::<f64>()
}

#[test]
fn huge_views_require_no_zero_buffer() -> Result<()> {
    let huge = scalar(1.)?.broadcast_as([1usize << 34])?;
    let (_, linear) = linearize_symbolic_many(
        |p| Ok(vec![p[0].clone(), p[0].detach()]),
        &[huge.clone(), huge],
    )?;
    assert!(matches!(
        linear.apply(&[Zero, Zero])?.as_slice(),
        [Zero, Zero]
    ));
    assert!(matches!(
        linear.transpose(&[Zero, Zero])?.as_slice(),
        [Zero, Unused]
    ));
    Ok(())
}

#[test]
fn integer_only_and_float_slots_are_distinct() -> Result<()> {
    let i = Tensor::full(1i64, (), &Device::Cpu)?;
    let (_, plan) = linearize_symbolic_many(|p| Ok(vec![p[0].clone(), scalar(1.)?]), &[i])?;
    assert!(plan.apply(&[Zero]).is_err());
    assert!(matches!(
        plan.apply(&[NoTangent])?.as_slice(),
        [NoTangent, Zero]
    ));
    assert!(matches!(
        plan.transpose(&[NoTangent, Value(scalar(3.)?)])?.as_slice(),
        [NoTangent]
    ));
    assert!(plan.transpose(&[Zero, Zero]).is_err());
    Ok(())
}

#[test]
fn zero_blocks_skip_replay_and_prune_parallel_roots() -> Result<()> {
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = calls.clone();
    let x = scalar(2.)?;
    let (_, lin) = linearize_symbolic_many(
        |p| {
            let z = checkpoint(
                move |v| {
                    counter.fetch_add(1, Ordering::Relaxed);
                    v.square()
                },
                &p[0],
            )?;
            let y = p[1].square()?;
            Ok(vec![z, y.clone(), y])
        },
        &[x.clone(), x.clone(), x.clone()],
    )?;
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    let out = lin.apply(&[Zero, Value(x.clone()), Unused])?;
    assert!(matches!(out[0], Zero));
    assert_eq!(value(&out[1])?, 8.);
    let g = parallel_backward(
        ParallelOptions {
            workers: 2,
            deterministic: true,
        },
        || lin.transpose(&[Zero, Value(x.clone()), Value(x.clone())]),
    )?;
    assert!(matches!(g.as_slice(), [Zero, Value(_), Unused]));
    assert_eq!(value(&g[1])?, 16.);
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    let derivative = grad(|v| {
        let mut g = lin.transpose(&[Zero, Value(v.clone()), Zero])?;
        let Value(y) = g.remove(1) else {
            panic!("disconnected direction")
        };
        Ok(y)
    })(&x)?;
    assert_eq!(derivative.to_scalar::<f64>()?, 4.);
    assert_eq!(value(&lin.transpose(&[Value(x), Zero, Zero])?[0])?, 8.);
    assert_eq!(calls.load(Ordering::Relaxed), 2);
    Ok(())
}
