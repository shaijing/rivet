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

#[test]
fn variable_results_and_captured_factory_values() -> Result<()> {
    let p = make_ir(
        |xs| {
            let parts = xs[0].split_with_sizes(&[1, 0, 2], 1)?;
            let joined = Tensor::cat(&[&parts[2], &parts[1], &parts[0]], 1)?;
            let rows = joined.iter_dim(0)?.collect::<Result<Vec<_>>>()?;
            let bias = Tensor::ones((1, 3), DType::F32, &Device::Cpu)?;
            rows[0].add(&bias)
        },
        &[spec(&[2, 3])],
    )?;
    let text = p.pliron_ir();
    for op in [
        "rivet.split_with_sizes",
        "rivet.cat",
        "rivet.narrow",
        "rivet.capture",
    ] {
        assert!(text.contains(op), "{text}");
    }
    let x = Tensor::arange(0f32, 6., &Device::Cpu)?.reshape((2, 3))?;
    assert_eq!(p.freeze()?.eval(&[x])?[0].to_vec::<f32>()?, [2., 3., 1.]);
    Ok(())
}

#[test]
fn structured_parameters_keep_integer_precision() -> Result<()> {
    let lo = (1i64 << 54) + 1;
    let x = Tensor::from_vec(vec![0i64, lo + 5, i64::MAX], 3, &Device::Cpu)?;
    let p = make_ir(
        |xs| xs[0].clamp(lo, lo + 7)?.topk_with_indices(2, 0, true, true),
        std::slice::from_ref(x.spec()),
    )?;
    let plan = p.freeze()?;
    let out = plan.eval(&[x])?;
    assert_eq!(out[0].to_vec::<i64>()?, [lo + 7, lo + 5]);
    assert_eq!(out[1].to_vec::<i64>()?, [2, 1]);
    assert!(
        plan.stablehlo_ir()
            .unwrap_err()
            .to_string()
            .contains("rivet.topk_with_indices")
    );
    let hlo = plan.stablehlo_ir_with(rivet_core::LoweringContext {
        target: rivet_core::LoweringTarget::Cpu,
    })?;
    assert!(hlo.contains("stablehlo.maximum") && hlo.contains("stablehlo.minimum"));
    assert!(hlo.contains("rivet_host_topk_with_indices_v1"));
    Ok(())
}

#[test]
fn static_lowering_rules_match_the_registry() {
    use rivet_core::{
        IrKind, LoweringContext, LoweringRule, LoweringStrategy::*, LoweringTarget::*, OpId,
        PRIMITIVES, primitives,
    };
    for def in &PRIMITIVES {
        assert_eq!(
            def.lowering.is_some(),
            def.ir_kind == IrKind::Direct,
            "{}",
            def.name
        );
    }
    fn check<Op: LoweringRule>(op: Op) {
        assert_eq!(Op::RULE, op.id().primitive().lowering.unwrap().rule);
    }
    check(primitives::Add);
    check(primitives::LayerNorm);
    check(primitives::TopK);
    check(primitives::Cholesky);
    let strategy = |id: OpId, target, dtype, eager| {
        id.primitive()
            .lowering_strategy(LoweringContext { target }, dtype, eager)
    };
    for id in [OpId::Conv2d, OpId::MaxPool2d, OpId::Add] {
        assert_eq!(strategy(id, Cpu, DType::F32, true), Some(StableHlo));
    }
    for id in [
        OpId::ConvTranspose1d,
        OpId::Addmm,
        OpId::Stft,
        OpId::LayerNorm,
        OpId::Normalize,
        OpId::MaskedMean,
        OpId::NanMean,
        OpId::RoundTo,
        OpId::Gelu,
        OpId::Silu,
        OpId::Dot,
        OpId::Cumsum,
        OpId::Norm,
        OpId::Clamp,
    ] {
        assert_eq!(
            strategy(id, Cpu, DType::F32, true),
            Some(Decomposition),
            "{id}"
        );
    }
    for target in [Portable, Cpu, Cuda] {
        assert_eq!(
            strategy(OpId::TopK, target, DType::F32, false),
            (target == Cpu).then_some(HostFfi)
        );
        for op in [OpId::TriangularSolve, OpId::Cholesky] {
            assert_eq!(
                strategy(op, target, DType::F32, false),
                Some(if target == Portable {
                    StableHlo
                } else {
                    VendorFfi
                })
            );
        }
        assert_eq!(
            strategy(OpId::Svd, target, DType::F64, false),
            (target != Portable).then_some(VendorFfi)
        );
        assert_eq!(
            strategy(OpId::Div, target, DType::I64, false),
            (target == Cpu).then_some(HostFfi)
        );
        assert_eq!(
            strategy(OpId::Var, target, DType::F32, true),
            Some(if target == Cpu {
                HostFfi
            } else {
                Decomposition
            })
        );
        assert_eq!(
            strategy(OpId::Var, target, DType::F32, false),
            Some(Decomposition)
        );
    }
}

#[test]
fn host_registry_and_dispatch_agree_for_every_direct_op() {
    use rivet_core::{
        HostFfiRegistration, LoweringContext, LoweringPlan, LoweringTarget, PRIMITIVES,
    };
    use std::collections::{HashMap, HashSet};
    let mut entries = HashMap::new();
    let mut symbols = HashSet::new();
    for entry in HostFfiRegistration::all() {
        assert!(!entry.kernel.is_empty());
        assert!(entries.insert(entry.id, entry.target).is_none());
        assert!(symbols.insert(entry.target));
        assert_eq!(entry.target, format!("rivet_host_{}_v1", entry.id.name()));
    }
    assert!(!entries.is_empty());
    for def in &PRIMITIVES {
        let mut host = false;
        for target in [
            LoweringTarget::Cpu,
            LoweringTarget::Cuda,
            LoweringTarget::Portable,
        ] {
            let ctx = LoweringContext { target };
            for dtype in [DType::I64, DType::F32] {
                for eager in [true, false] {
                    let plan = def.lowering_plan(ctx, dtype, eager);
                    assert_eq!(
                        plan.map(LoweringPlan::strategy),
                        def.lowering_strategy(ctx, dtype, eager)
                    );
                    match plan {
                        Some(LoweringPlan::HostFfi(name)) => {
                            host = true;
                            assert_eq!(target, LoweringTarget::Cpu);
                            assert_eq!(entries.get(&def.id), Some(&name));
                        }
                        Some(LoweringPlan::VendorFfi(name)) => {
                            assert_ne!(target, LoweringTarget::Portable);
                            assert!(!symbols.contains(name));
                        }
                        _ => {}
                    }
                }
            }
        }
        assert_eq!(host, entries.contains_key(&def.id), "{}", def.name);
    }
}
