use rivet_core::{Device, IrKind, OpId, Tensor, make_ir};
use rivet_xla::{Result, XlaClient};

#[test]
fn cpu_registry_and_typed_calls() -> Result<()> {
    let client = XlaClient::cpu()?;
    let d = client.device();
    for &id in OpId::all() {
        if id.primitive().ir_kind == IrKind::Direct {
            assert_eq!(
                d.supported_dtypes(id),
                Device::Cpu.supported_dtypes(id),
                "{id}"
            );
        }
    }
    let x = Tensor::from_vec(vec![4f32, 1., 1., 3.], (2, 2), d)?;
    let i = Tensor::from_vec(vec![1i64, 0], 2, d)?;
    let f = |xs: &[Tensor]| -> rivet_core::Result<Vec<Tensor>> {
        let x = &xs[0];
        Ok(vec![
            x.clamp_min(1.5f32)?,
            x.clamp_max(2.5f32)?,
            x.movedim(0, 1)?,
            x.get(0)?,
            x.std_with_correction(1, 0)?,
            x.var_with_correction(1, 0)?,
            x.symmetric_matmul(x, false)?,
            x.triangular_matmul(x, false, false)?,
            x.slice_scatter0(&x.narrow(0, 0, 1)?, 1)?,
            xs[1].one_hot(2)?,
            x.inv()?,
            x.det()?,
        ])
    };
    let expected = f(&[x.cpu()?, i.cpu()?])?;
    let xs = [x, i];
    for outputs in [f(&xs)?, client.jit(f).call(&xs)?] {
        for (a, b) in outputs.iter().zip(&expected) {
            assert_eq!(a.device(), d);
            assert_eq!(a.dtype(), b.dtype());
            assert_eq!(
                a.cpu()?.to_dtype(rivet_core::DType::F64)?.to_vec::<f64>()?,
                b.to_dtype(rivet_core::DType::F64)?.to_vec::<f64>()?
            );
        }
    }
    Ok(())
}

#[test]
fn stable_sort_round_trip() -> Result<()> {
    let client = XlaClient::cpu()?;
    let x = Tensor::from_vec(vec![2f32, 3., 1.], 3, &Device::Cpu)?;
    let p = make_ir(
        |xs| xs[0].topk_with_indices(2, 0, true, true),
        std::slice::from_ref(x.spec()),
    )?;
    let module = p.stablehlo_ir_with(rivet_core::LoweringContext::for_location(
        client.device().to_owned(),
    )?)?;
    assert!(module.contains("stablehlo.sort") && !module.contains("custom_call"));
    let ys = client.compile_stablehlo(&module)?.run(&[x])?;
    assert_eq!(ys[0].to_vec::<f32>()?, [3., 2.]);
    assert_eq!(ys[1].to_vec::<i64>()?, [1, 0]);
    Ok(())
}

#[test]
fn integer_statistics_preserve_full_width_in_eager_and_jit() -> Result<()> {
    let client = XlaClient::cpu()?;
    let n = i64::MAX - 2;
    let x = Tensor::from_slice(&[n, n + 1, n + 2], 3, client.device())?;
    let stats = |xs: &[Tensor]| -> rivet_core::Result<Vec<Tensor>> {
        let x = &xs[0];
        let (var, mean) = x.var_mean(0)?;
        let (std, avg) = x.std_mean(0)?;
        Ok(vec![
            x.mean(0)?,
            x.mean_keepdim(0)?,
            x.mean_all()?,
            x.var(0)?,
            x.var_keepdim(0)?,
            x.var_with_correction(0, 0)?,
            x.std(0)?,
            x.std_keepdim(0)?,
            x.std_with_correction(0, 0)?,
            var,
            mean,
            std,
            avg,
        ])
    };
    let xs = [x];
    let expected = stats(&[xs[0].cpu()?])?;
    for outputs in [stats(&xs)?, client.jit(stats).call(&xs)?] {
        assert_eq!(outputs.len(), expected.len());
        for (actual, reference) in outputs.iter().zip(&expected) {
            assert_eq!(actual.device(), client.device());
            assert_eq!(actual.dims(), reference.dims());
            assert_eq!(actual.cpu()?.to_vec::<i64>()?, reference.to_vec::<i64>()?);
        }
    }
    Ok(())
}

#[test]
fn explicit_state_drives_value_specialization() -> Result<()> {
    use rivet_core::{DType, Generator};
    let client = XlaClient::cpu()?;
    let sample = |xs: &[Tensor]| {
        let (labels, next) = xs[0].rng_randint(0, 3, 12, DType::I64)?;
        Ok((labels.argwhere()?, next))
    };
    let run = client.jit(sample);
    for seed in [0, u64::MAX, 13, 0] {
        let mut g = Generator::new(seed);
        let labels = Tensor::randint(0, 3, 12, DType::I64, &Device::Cpu, &mut g)?;
        let expected = labels.argwhere()?;
        let state = Tensor::rng_state(seed, client.device())?;
        for (indices, next) in [sample(std::slice::from_ref(&state))?, run.call(&[state])?] {
            assert_eq!(indices.dims(), expected.dims());
            assert_eq!(indices.cpu()?.to_vec::<i64>()?, expected.to_vec::<i64>()?);
            assert_eq!(next.cpu()?.to_scalar::<i64>()? as u64, g.state());
        }
    }
    Ok(())
}

#[test]
fn cpu_composed_graph_uses_standard_ops() -> Result<()> {
    let client = XlaClient::cpu()?;
    let x = Tensor::from_vec(vec![1f32, 2., 3., 4., 5., 6.], (2, 3), client.device())?;
    let p = make_ir(
        |xs| {
            let x = &xs[0];
            Ok(vec![
                x.gram(false)?,
                x.layer_norm(&[3], None, None, 1e-7)?,
                x.rfft(-1, None, rivet_core::FftNorm::Backward)?,
            ])
        },
        std::slice::from_ref(x.spec()),
    )?;
    let module = p.stablehlo_ir_with(rivet_core::LoweringContext::for_location(Device::Cpu)?)?;
    for op in ["stablehlo.dot_general", "stablehlo.reduce", "stablehlo.fft"] {
        assert!(module.contains(op), "missing {op}");
    }
    assert!(!module.contains("custom_call"));
    let ys = client.compile_stablehlo(&module)?.run(&[x])?;
    assert_eq!(ys[0].to_vec::<f32>()?, [14., 32., 32., 77.]);
    let norm = ys[1].to_vec::<f32>()?;
    assert!((norm[0] + 1.5f32.sqrt()).abs() < 1e-6);
    assert_eq!(ys[2].to_vec::<f32>()?[0], 6.);
    Ok(())
}

#[test]
fn cat_and_stack_lower_to_portable_concatenate() -> Result<()> {
    let client = XlaClient::cpu()?;
    let x = Tensor::from_slice(&[1i32, 2, 3, 4], (2, 2), client.device())?;
    let y = x.transpose(0, 1)?;
    let p = make_ir(
        |xs| {
            Ok((
                Tensor::cat(&[&xs[0], &xs[1]], 1)?,
                Tensor::stack(&[&xs[0], &xs[1]], 1)?,
            ))
        },
        &[x.spec().clone(), y.spec().clone()],
    )?;
    let hlo = p.stablehlo_ir()?;
    assert_eq!(hlo.matches("stablehlo.concatenate").count(), 2, "{hlo}");
    assert!(hlo.contains("stablehlo.reshape") && !hlo.contains("custom_call"));
    let cat = Tensor::cat(&[&x, &y], 1)?;
    let stack = Tensor::stack(&[&x, &y], 1)?;
    let outputs = client.compile_stablehlo(&hlo)?.run(&[x, y])?;
    for (actual, eager) in outputs.iter().zip([cat, stack]) {
        assert_eq!(actual.dims(), eager.dims());
        assert_eq!(actual.to_vec::<i32>()?, eager.to_vec::<i32>()?);
    }
    Ok(())
}
