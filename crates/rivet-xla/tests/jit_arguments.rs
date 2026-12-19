use rivet_core::{Device, Tensor};
use rivet_xla::{JitOptions, XlaClient};

#[test]
fn dynamic_values_share_executables_and_static_values_retrace() -> rivet_xla::Result<()> {
    let client = XlaClient::cpu()?;
    let step = client.jit_with_options(
        JitOptions {
            static_argnames: vec!["count".into()],
            ..Default::default()
        },
        |args| {
            let mut x = args[0].tensor()?.clone();
            for _ in 0..args[2].static_int()? {
                x = x.broadcast_mul(args[1].tensor()?)?;
            }
            Ok(x)
        },
    );
    let names = ["x".into(), "scale".into(), "count".into()];
    let x = Tensor::from_slice(&[1f32, 3.], (2,), &Device::Cpu)?;
    for (factor, count, expected) in [(2., 1, 2.), (3., 1, 3.), (2., 2, 4.)] {
        let y = step.call_named(&names, &[x.clone().into(), factor.into(), count.into()])?;
        assert_eq!(y.to_vec::<f32>()?, [expected, expected * 3.]);
    }
    let info = step.cache_info();
    assert_eq!(
        (info.hits, info.compilations, info.last_miss),
        (1, 2, Some("static_argument"))
    );
    assert_eq!(client.cache_info().compilations, 2);
    Ok(())
}

#[test]
fn weak_scalar_expressions_keep_their_promotion_rule() -> rivet_xla::Result<()> {
    let step = rivet_xla::jit_with_options(JitOptions::default(), |args| {
        let alpha = args[1].tensor()?.square()?.add_scalar(1f64)?;
        args[0].tensor()?.broadcast_mul(&alpha)
    });
    let x = Tensor::from_slice(&[1f32, 3.], (2,), &Device::Cpu)?;
    let y = step.call(&[x.into(), 2.0.into()])?;
    assert_eq!(y.to_vec::<f32>()?, [5., 15.]);
    Ok(())
}

#[test]
fn inner_cache_hit_restores_weak_scalar_outputs() -> rivet_xla::Result<()> {
    let inner = rivet_xla::jit_with_options(JitOptions::default(), |args| {
        args[0].tensor()?.broadcast_add(args[1].tensor()?)
    });
    let outer = rivet_xla::jit_with_options(JitOptions::default(), |args| {
        let alpha = inner.call(&args[1..])?;
        args[0].tensor()?.broadcast_mul(&alpha)
    });
    let _ = inner.call(&[2.into(), 1.5.into()])?;
    let x = Tensor::from_slice(&[1f32, 3.], (2,), &Device::Cpu)?;
    let y = outer.call(&[x.into(), 1.into(), 0.5.into()])?;
    assert_eq!(y.to_vec::<f32>()?, [1.5, 4.5]);
    assert_eq!(inner.cache_info().hits, 1);
    Ok(())
}
