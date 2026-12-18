use rivet_core::{
    DType, Device, Result, Tensor, TensorSpec, TransformContext, TransformKind, make_ir,
};

fn spec(dims: &[usize]) -> TensorSpec {
    TensorSpec::new(dims, DType::F32, Device::Cpu)
}
#[test]
fn traced_function_has_real_ssa_and_can_replay() -> Result<()> {
    let bias = Tensor::ones(4, DType::F32, &Device::Cpu)?;
    let p = make_ir(
        |xs| {
            let a = xs[0].matmul(&xs[1])?.broadcast_add(&bias)?.gelu()?;
            Ok((a.sum_dims(&[-1], true)?, a))
        },
        &[spec(&[2, 3]), spec(&[3, 4])],
    )?;
    p.verify()?;
    let text = p.pliron_ir();
    for op in [
        "rivet.matmul",
        "rivet.broadcast_add",
        "rivet.capture",
        "rivet.gelu",
        "rivet.sum_dims",
        "rivet.return",
    ] {
        assert!(text.contains(op), "{text}");
    }
    let plan = p.freeze()?;
    drop(p);
    let inputs = [
        Tensor::ones((2, 3), DType::F32, &Device::Cpu)?,
        Tensor::ones((3, 4), DType::F32, &Device::Cpu)?,
    ];
    let expected = inputs[0].matmul(&inputs[1])?.broadcast_add(&bias)?.gelu()?;
    let ys = std::thread::spawn(move || plan.eval(&inputs))
        .join()
        .expect("worker")?;
    assert_eq!(
        ys[0].to_vec::<f32>()?,
        expected.sum_keepdim(1)?.to_vec::<f32>()?
    );
    assert_eq!(ys[1].to_vec::<f32>()?, expected.to_vec::<f32>()?);
    Ok(())
}

#[test]
fn scope_recovers_after_failure() -> Result<()> {
    assert!(make_ir(|x| x[0].matmul(&x[0]), &[spec(&[2, 3])]).is_err());
    assert_eq!(TransformContext::depth(), 0);
    let p = make_ir(|xs| xs[0].sin()?.square(), &[spec(&[1])])?;
    assert!(p.eval(&[]).is_err());
    assert!(
        TransformContext::scope(TransformKind::Ir, || Tensor::abstract_tracer(spec(&[1]))?
            .square())
        .is_err()
    );
    Ok(())
}

#[test]
fn tracing_can_be_nested_and_unwinds_cleanly() -> Result<()> {
    let failure = std::panic::catch_unwind(|| {
        make_ir(
            |x| -> Result<Tensor> {
                let _ = x[0].exp()?;
                panic!("callback");
            },
            &[spec(&[2])],
        )
    });
    assert!(failure.is_err());
    assert_eq!(TransformContext::depth(), 0);
    let p = make_ir(
        |xs| {
            let nested = make_ir(|xs| xs[0].square(), &[spec(&[2])])?;
            nested.eval(xs)?[0].add(&xs[0])
        },
        &[spec(&[2])],
    )?;
    let x = Tensor::ones(2, DType::F32, &Device::Cpu)?;
    assert_eq!(p.eval(&[x])?[0].to_vec::<f32>()?, [2., 2.]);
    Ok(())
}

#[test]
fn traced_inputs_remain_abstract_at_large_sizes() -> Result<()> {
    let p = make_ir(
        |a| {
            let x = a[0].mul_scalar(2.0f32)?;
            assert!(x.is_abstract());
            assert_eq!(x.storage_bytes(), 0);
            Ok((x.clone(), x))
        },
        &[spec(&[1_000_000, 1_000_000])],
    )?;
    assert_eq!(p.outputs(), vec![spec(&[1_000_000, 1_000_000]); 2]);
    Ok(())
}

#[test]
fn stablehlo_exports_verified_ssa_and_frozen_captures() -> Result<()> {
    let bias = Tensor::ones(4, DType::F32, &Device::Cpu)?;
    let p = make_ir(
        |xs| {
            let y = xs[0].matmul(&xs[1])?.broadcast_add(&bias)?.gelu()?;
            Ok((y.sum_dims(&[-1], true)?, y))
        },
        &[spec(&[2, 3]), spec(&[3, 4])],
    )?;
    let hlo = p.stablehlo_ir()?;
    for name in [
        "stablehlo.dot_general",
        "stablehlo.constant",
        "stablehlo.broadcast_in_dim",
        "stablehlo.tanh",
        "stablehlo.reduce",
        "tensor<2x1xf32>",
    ] {
        assert!(hlo.contains(name), "{hlo}");
    }
    assert!(!hlo.contains("rivet."));
    let frozen = p.freeze()?;
    drop(p);
    assert_eq!(
        hlo,
        std::thread::spawn(move || frozen.stablehlo_ir())
            .join()
            .unwrap()?
    );
    Ok(())
}

#[test]
fn unsupported_stablehlo_does_not_disable_replay() -> Result<()> {
    let x = Tensor::ones(2, DType::I32, &Device::Cpu)?;
    let p = make_ir(
        |xs| xs[0].floor_divide(&xs[0]),
        std::slice::from_ref(x.spec()),
    )?;
    let error = p.stablehlo_ir().unwrap_err().to_string();
    assert!(error.contains("rivet.floor_divide"), "{error}");
    assert_eq!(p.eval(&[x])?[0].dims(), &[2]);
    Ok(())
}

#[test]
fn jit_has_a_distinct_staging_frame() -> Result<()> {
    let p = rivet_core::trace_jit(
        |xs| {
            let frame = xs[0].trace_frame().unwrap();
            assert_eq!(frame.kind, TransformKind::Jit);
            assert_eq!(Some(frame), TransformContext::current());
            let y = xs[0].square()?;
            assert!(y.is_abstract());
            assert_eq!(y.trace_frame(), Some(frame));
            Ok(y)
        },
        &[spec(&[2])],
    )?;
    assert_eq!(TransformContext::depth(), 0);
    assert!(p.stablehlo_ir()?.contains("stablehlo.multiply"));
    Ok(())
}
