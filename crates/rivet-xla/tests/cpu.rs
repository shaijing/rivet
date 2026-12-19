use rivet_core::{DType, Device, Tensor, make_ir};
use rivet_xla::{Error, Result, XlaClient};

#[test]
fn compile_and_reuse() -> Result<()> {
    let client = XlaClient::cpu()?;
    assert_eq!(client.platform_name()?.to_lowercase(), "cpu");
    let x = Tensor::from_vec(vec![0f32, 1., 2., 3., 4., 5.], (3, 2), &Device::Cpu)?.t()?;
    let w = Tensor::ones((3, 4), DType::F32, &Device::Cpu)?;
    let bias = Tensor::ones(4, DType::F32, &Device::Cpu)?;
    let p = make_ir(
        |xs| {
            let y = xs[0].matmul(&xs[1])?.broadcast_add(&bias)?.gelu()?;
            Ok((y.sum_dims(&[-1], true)?, y))
        },
        &[x.spec().clone(), w.spec().clone()],
    )?;
    let exe = client.compile(&p)?;
    assert_eq!(exe.inputs(), p.inputs());
    assert_eq!(exe.outputs(), p.outputs());
    assert!(matches!(exe.run(&[]), Err(Error::Arity { .. })));
    assert!(matches!(
        exe.run(&[w.clone(), x.clone()]),
        Err(Error::Input(0))
    ));
    for input in [x.clone(), x.neg()?] {
        let args = [input, w.clone()];
        let actual = exe.run(&args)?;
        for (y, z) in actual.iter().zip(p.eval(&args)?) {
            for (v, u) in y.to_vec::<f32>()?.iter().zip(z.to_vec::<f32>()?) {
                assert!((v - u).abs() < 1e-5, "{v} vs {u}");
            }
        }
    }
    Ok(())
}

#[test]
fn offset_and_scalar() -> Result<()> {
    let x = Tensor::from_vec(vec![1f64, 2., 3., 4.], 4, &Device::Cpu)?.narrow(0, 1, 2)?;
    let p = make_ir(
        |xs| xs[0].square()?.sum_all(),
        std::slice::from_ref(x.spec()),
    )?;
    let exe = XlaClient::cpu()?.compile_frozen(&p.freeze()?)?;
    drop(p);
    assert_eq!(exe.run(&[x])?[0].to_vec0::<f64>()?, 13.);
    Ok(())
}

#[test]
fn standalone_stablehlo() -> Result<()> {
    let x = Tensor::from_vec(vec![2f32, -3., 4., 5.], (2, 2), &Device::Cpu)?;
    let p = make_ir(
        |xs| Ok((xs[0].square()?, xs[0].sum_all()?)),
        std::slice::from_ref(x.spec()),
    )?;
    let exe = XlaClient::cpu()?.compile_stablehlo(&p.stablehlo_ir()?)?;
    assert_eq!(exe.inputs(), p.inputs());
    assert_eq!(exe.outputs(), p.outputs());
    let ys = exe.run(&[x])?;
    assert_eq!(ys[0].to_vec::<f32>()?, [4., 9., 16., 25.]);
    assert_eq!(ys[1].to_vec0::<f32>()?, 8.);
    Ok(())
}

#[test]
fn cpu_and_portable_triangular_solve() -> Result<()> {
    use rivet_core::{LoweringContext, LoweringTarget};
    let client = XlaClient::cpu()?;
    let a = Tensor::from_slice(&[2f64, 99., 3., 4.], (2, 2), &Device::Cpu)?;
    let b = Tensor::from_slice(&[8f64, 20.], 2, &Device::Cpu)?;
    let plan = make_ir(
        |xs| xs[0].triangular_solve(&xs[1], false, false),
        &[a.spec().clone(), b.spec().clone()],
    )?;
    plan.verify()?;
    let portable = plan.stablehlo_ir()?;
    let cpu = plan.stablehlo_ir_with(LoweringContext {
        target: LoweringTarget::Cpu,
    })?;
    assert!(
        portable.contains("stablehlo.triangular_solve"),
        "{portable}"
    );
    assert!(
        cpu.contains("stablehlo.triangular_solve") && !cpu.contains("custom_call"),
        "{cpu}"
    );
    let inputs = [a, b];
    for y in [
        plan.eval(&inputs)?,
        client.compile(&plan)?.run(&inputs)?,
        client.compile_stablehlo(&cpu)?.run(&inputs)?,
        client.compile_stablehlo(&portable)?.run(&inputs)?,
    ] {
        assert_eq!(y[0].to_vec::<f64>()?, [4., 2.]);
    }
    assert_eq!(inputs[1].to_vec::<f64>()?, [8., 20.]);
    Ok(())
}
