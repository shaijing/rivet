use rivet_core::{Device, Tensor, TransformContext, TransformKind, grad, make_ir};
use rivet_xla::{Result, XlaClient, jit};
use std::sync::atomic::{AtomicUsize, Ordering};

fn scalar(x: f32) -> rivet_core::Result<Tensor> {
    Tensor::from_vec(vec![x], (), &Device::Cpu)
}

#[test]
fn jit_composes_with_ad_and_staging() -> Result<()> {
    let traces = AtomicUsize::new(0);
    let client = XlaClient::cpu()?;
    let f = client.jit(|xs| {
        assert_eq!(
            TransformContext::current().unwrap().kind,
            TransformKind::Jit
        );
        assert!(xs[0].is_abstract());
        traces.fetch_add(1, Ordering::Relaxed);
        xs[0].square()
    });
    let x = scalar(3.)?;
    let derivative = |x: &Tensor| grad(|t| f.call(std::slice::from_ref(t)), x);
    assert_eq!(derivative(&x)?.to_vec0::<f32>()?, 6.);
    assert_eq!(client.cache_info().size, 0);
    assert_eq!(f.call(&[scalar(2.)?])?.to_vec0::<f32>()?, 4.);
    assert_eq!(client.cache_info().misses, 1);
    assert_eq!(grad(derivative, &x)?.to_vec0::<f32>()?, 2.);
    let p = make_ir(|xs| f.call(xs), std::slice::from_ref(x.spec()))?;
    assert!(p.pliron_ir().contains("rivet.square"));
    assert_eq!(traces.load(Ordering::Relaxed), 1);
    assert_eq!(f.cache_info().hits, 3);
    f.clear_cache();
    assert_eq!(f.call(&[x])?.to_vec0::<f32>()?, 9.);
    assert_eq!(traces.load(Ordering::Relaxed), 2);
    assert_eq!(client.cache_info().hits, 1);
    Ok(())
}

#[test]
fn concurrent_calls_share_one_trace() -> Result<()> {
    let count = AtomicUsize::new(0);
    let f = jit(|xs| {
        count.fetch_add(1, Ordering::Relaxed);
        Ok((xs[0].square()?, xs[0].neg()?))
    })?;
    std::thread::scope(|scope| {
        for i in 1..=8 {
            let f = &f;
            scope.spawn(move || {
                let t = scalar(i as f32).unwrap();
                let (sq, neg) = f.call(&[t]).unwrap();
                assert_eq!(sq.to_vec0::<f32>().unwrap(), (i * i) as f32);
                assert_eq!(neg.to_vec0::<f32>().unwrap(), -(i as f32));
            });
        }
    });
    assert_eq!(count.load(Ordering::Relaxed), 1);
    assert_eq!(f.cache_info().hits, 7);
    Ok(())
}

#[test]
fn compilation_cache_includes_constants_and_survives_clear() -> Result<()> {
    let client = XlaClient::cpu()?;
    let x = scalar(2.)?;
    let p = |v: f32| make_ir(|xs| xs[0].add(&scalar(v)?), std::slice::from_ref(x.spec()));
    let first = client.compile(&p(1.)?)?;
    client.clone().compile_stablehlo(&p(1.)?.stablehlo_ir()?)?;
    let second = client.compile(&p(2.)?)?;
    assert_eq!(client.cache_info().misses, 2);
    assert_eq!(client.cache_info().hits, 1);
    client.clear_cache();
    assert_eq!(client.cache_info().size, 0);
    for (exe, expected) in [(first, 3.), (second, 4.)] {
        assert_eq!(
            exe.run(std::slice::from_ref(&x))?[0].to_vec0::<f32>()?,
            expected
        );
    }
    Ok(())
}
