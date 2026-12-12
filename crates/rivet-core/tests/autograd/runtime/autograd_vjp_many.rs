#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Error, Result, Tensor,
    autograd::{
        AutogradErrorKind, MultiPullback, StructuredPullback, TransformError, grad,
        is_grad_enabled, no_grad, try_vjp_many, try_vjp_structured, vjp_many, vjp_structured,
    },
};
use std::{cell::Cell, collections::BTreeMap, thread};

const CPU: Device = Device::Cpu;
fn scalar(x: f64) -> Result<Tensor> {
    Tensor::full(x, (), &CPU)
}

fn product_sum(xs: &[Tensor]) -> Result<Vec<Tensor>> {
    Ok(vec![xs[0].mul(&xs[1])?, xs[0].add(&xs[1])?])
}

fn pair(xs: &[Tensor]) -> Result<[f64; 2]> {
    assert_eq!(xs.len(), 2);
    Ok([xs[0].to_scalar()?, xs[1].to_scalar()?])
}

fn mismatch<T>(result: Result<T>) {
    assert!(matches!(result,Err(Error::Autograd(e)) if e.kind == AutogradErrorKind::SeedMismatch));
}

#[test]
fn product_and_sum_reuse_once_evaluated_trace_across_threads() -> Result<()> {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<MultiPullback>();
    send_sync::<StructuredPullback<(Tensor, Vec<Tensor>)>>();
    let calls = Cell::new(0);
    let x = scalar(2.)?.require_grad()?;
    x.backward()?;
    let previous = x.grad()?.unwrap();
    let y = scalar(3.)?.require_grad()?;
    let (out, pb) = vjp_many(
        |p| {
            calls.set(calls.get() + 1);
            assert!(p.iter().all(Tensor::is_leaf));
            product_sum(p)
        },
        &[x.clone(), y.clone()],
    )?;
    assert_eq!(pair(&out)?, [6., 5.]);
    assert!(out.iter().all(|t| !t.requires_grad()));
    mismatch(pb.apply(&[]));
    mismatch(pb.apply_scalar());
    mismatch(pb.apply(&[scalar(1.)?, Tensor::ones(1, DType::F64, &CPU)?]));
    mismatch(pb.apply(&[scalar(1.)?, Tensor::ones((), DType::F32, &CPU)?]));
    let old = pb.apply(&[scalar(5.)?, scalar(-1.)?])?;
    thread::scope(|s| {
        for n in 1..=8 {
            let pb = &pb;
            s.spawn(move || {
                let a = f64::from(n);
                let b = 2. - a;
                let grads = pb.apply(&[scalar(a).unwrap(), scalar(b).unwrap()]).unwrap();
                assert_eq!(pair(&grads).unwrap(), [a * 3. + b, a * 2. + b]);
            });
        }
    });
    assert_eq!(calls.get(), 1);
    assert_eq!(pair(&old)?, [14., 9.]);
    assert_eq!(x.grad()?.unwrap().id(), previous.id());
    assert!(y.grad()?.is_none());
    assert!(pb.into_single().is_err());
    Ok(())
}

#[test]
fn repeated_inputs_roots_and_ancestors_keep_all_edges() -> Result<()> {
    let x = scalar(2.)?;
    let (_, pb) = vjp_many(
        |xs| {
            assert_ne!(xs[0].id(), xs[1].id());
            assert!(xs[0].same_storage(&xs[1]));
            let z = xs[0].mul(&xs[1])?;
            Ok(vec![z.clone(), z.square()?, z, xs[1].clone()])
        },
        &[x.clone(), x],
    )?;
    // At z=4 its total incoming seed is 1 + 2*2*4 + 3 = 20.
    assert_eq!(
        pair(&pb.apply(&[scalar(1.)?, scalar(2.)?, scalar(3.)?, scalar(4.)?])?)?,
        [40., 44.]
    );
    Ok(())
}

#[test]
fn constant_outputs_validate_seeds_and_unused_inputs_preserve_metadata() -> Result<()> {
    let empty = Tensor::zeros([0, 2], DType::F32, &CPU)?;
    let input = scalar(3.)?;
    let captured = scalar(8.)?.require_grad()?;
    let weak = captured.weak_storage();
    let (_, pb) = vjp_many(
        move |p| Ok(vec![p[1].square()?, captured.square()?, p[0].detach()]),
        &[empty.clone(), input],
    )?;
    assert!(weak.upgrade().is_none());
    mismatch(pb.apply(&[scalar(1.)?, scalar(2.)?, scalar(3.)?]));
    let dx = pb.apply(&[scalar(2.)?, scalar(1.)?, empty.clone()])?;
    assert_eq!(dx[0].shape(), empty.shape());
    assert_eq!(dx[0].dtype(), DType::F32);
    assert_eq!(dx[1].to_scalar::<f64>()?, 12.);
    Ok(())
}

#[test]
fn nested_tree_checks_every_dynamic_branch_before_execution() -> Result<()> {
    let x = scalar(2.)?;
    let (out, pb) = vjp_structured(
        |p| {
            Ok((
                BTreeMap::from([("a", Some(p[0].square()?)), ("b", None)]),
                vec![vec![p[0].clone()], vec![]],
                [p[0].mul_scalar(3f64)?],
            ))
        },
        std::slice::from_ref(&x),
    )?;
    assert_eq!(out.0["a"].as_ref().unwrap().to_scalar::<f64>()?, 4.);
    assert!(!out.1[0][0].requires_grad());
    let mut seeds = (
        BTreeMap::from([("a", Some(scalar(1.)?)), ("b", None)]),
        vec![vec![scalar(2.)?], vec![]],
        [scalar(3.)?],
    );
    let answer = pb.apply(&seeds)?;
    assert_eq!(answer[0].to_scalar::<f64>()?, 15.);
    seeds.1.swap(0, 1);
    mismatch(pb.apply(&seeds));
    seeds.1.swap(0, 1);
    seeds.0.insert("a", None);
    seeds.0.insert("b", Some(scalar(1.)?));
    mismatch(pb.apply(&seeds));
    seeds.0 = BTreeMap::from([("a", Some(scalar(1.)?)), ("c", None)]);
    mismatch(pb.apply(&seeds));
    seeds.0 = BTreeMap::from([("a", Some(scalar(2.)?)), ("b", None)]);
    assert_eq!(pb.apply(&seeds)?[0].to_scalar::<f64>()?, 19.);
    Ok(())
}

#[test]
fn outer_inputs_and_outer_seeds_remain_differentiable() -> Result<()> {
    let x = scalar(2.)?;
    let y = scalar(3.)?;
    let derivative = grad(|t| {
        let (out, pb) = vjp_many(product_sum, &[t.clone(), y.clone()])?;
        let v = pb.apply(&[t.clone(), scalar(1.)?])?;
        // d[t*y + (t*t+1)] / dt = y+2*t
        out[0].add(&v[1])
    });
    assert_eq!(derivative(&x)?.to_scalar::<f64>()?, 7.);
    let mut escaped = None;
    let (_, outer) = vjp_many(
        |p| {
            let (out, inner) = vjp_many(product_sum, p)?;
            escaped = Some(inner);
            Ok(out)
        },
        &[x.clone(), y.clone()],
    )?;
    assert!(
        matches!(escaped.unwrap().apply(&[scalar(1.)?,scalar(2.)?]),Err(Error::Autograd(e)) if e.kind==AutogradErrorKind::HigherOrderUnsupported)
    );
    assert_eq!(pair(&outer.apply(&[x, scalar(1.)?])?)?, [7., 5.]);
    Ok(())
}

#[test]
fn failures_restore_mode_and_do_not_retain_callbacks_or_results() -> Result<()> {
    let x = scalar(3.)?;
    no_grad(|| -> Result<()> {
        let bad = try_vjp_many(|_| Err("user callback"), std::slice::from_ref(&x));
        assert!(matches!(
            bad,
            Err(TransformError::Callback("user callback"))
        ));
        let bad = try_vjp_structured(
            |_| Err::<(Tensor, Tensor), _>("tree callback"),
            std::slice::from_ref(&x),
        );
        assert!(matches!(
            bad,
            Err(TransformError::Callback("tree callback"))
        ));
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = vjp_many(|_| panic!("callback panic"), std::slice::from_ref(&x));
        }));
        assert!(panic.is_err());
        assert!(!is_grad_enabled());
        assert!(vjp_many(|_| panic!("must not evaluate"), &[]).is_err());
        assert!(vjp_many(|_| Ok(vec![]), std::slice::from_ref(&x)).is_err());
        assert!(
            matches!(vjp_many(|p|Ok(vec![p[0].clone(),p[0].to_mask()?]),std::slice::from_ref(&x)),Err(Error::Autograd(e)) if e.kind==AutogradErrorKind::BackwardUnsupported)
        );
        assert!(!is_grad_enabled());
        Ok(())
    })?;
    let weak = x.weak_storage();
    let (out, pb) = vjp_many(|p| Ok(vec![p[0].square()?]), &[x])?;
    let output = out[0].weak_storage();
    drop(out);
    assert!(output.upgrade().is_none() && weak.upgrade().is_some());
    assert_eq!(pb.apply_scalar()?[0].to_scalar::<f64>()?, 6.);
    let single = pb.into_single()?;
    assert_eq!(single.apply_scalar()?.to_scalar::<f64>()?, 6.);
    drop(single);
    assert!(weak.upgrade().is_none());
    Ok(())
}

#[test]
fn noncontiguous_cotangents_match_a_broadcast_directional_difference() -> Result<()> {
    let x = Tensor::from_slice(&[0.2f64, -0.7], [2, 1], &CPU)?;
    let y = Tensor::from_slice(&[1.5f64, -0.4, 0.8], 3, &CPU)?;
    let u = Tensor::from_slice(&[-0.5f64, 0.1], [2, 1], &CPU)?;
    let v = Tensor::from_slice(&[0.1f64, -0.6, 0.5], 3, &CPU)?;
    let a = Tensor::arange(1f64, 7., &CPU)?.reshape([3, 2])?.t()?;
    let b = a
        .mul_scalar(0.4f64)?
        .narrow(0, 0, 1)?
        .broadcast_as([2, 3])?;
    assert!(!a.is_contiguous() && !b.is_contiguous());
    let f = |p: &[Tensor]| -> Result<_> {
        Ok((
            p[0].broadcast_mul(&p[1])?.sin()?,
            p[0].broadcast_add(&p[1])?.square()?,
        ))
    };
    let (_, pb) = vjp_structured(f, &[x.clone(), y.clone()])?;
    let gradients = pb.apply(&(a.clone(), b.clone()))?;
    assert_eq!(gradients[0].shape(), x.shape());
    assert_eq!(gradients[1].shape(), y.shape());
    let actual = gradients[0]
        .mul(&u)?
        .sum_all()?
        .add(&gradients[1].dot(&v)?)?
        .to_scalar::<f64>()?;
    let objective = |eps: f64| -> Result<f64> {
        let (first, second) = f(&[x.add(&u.mul_scalar(eps)?)?, y.add(&v.mul_scalar(eps)?)?])?;
        first.mul(&a)?.add(&second.mul(&b)?)?.sum_all()?.to_scalar()
    };
    for step in [1e-5, 1e-6] {
        let expected = (objective(step)? - objective(-step)?) / (2. * step);
        assert!((actual - expected).abs() < 1e-8, "{actual} != {expected}");
    }
    Ok(())
}
