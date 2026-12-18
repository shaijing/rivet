use rivet_core::{Device, IrKind, OpId, Tensor, make_ir};
use rivet_xla::{Result, XlaClient};

#[test]
fn cpu_registry_and_typed_calls() -> Result<()> {
    let client = XlaClient::cpu()?;
    let d = client.device();
    for &id in OpId::all() {
        if id.primitive().ir_kind == IrKind::Direct {
            assert!(!d.supported_dtypes(id).is_empty(), "{id}");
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
fn custom_call_round_trip() -> Result<()> {
    let client = XlaClient::cpu()?;
    let x = Tensor::from_vec(vec![2f32, 3., 1.], 3, &Device::Cpu)?;
    let p = make_ir(
        |xs| xs[0].topk_with_indices(2, 0, true, true),
        std::slice::from_ref(x.spec()),
    )?;
    let module = p.stablehlo_ir_with(rivet_core::LoweringContext::for_location(
        client.device().location(),
    ))?;
    assert!(module.contains("rivet_cpu_kernel_v1"));
    let ys = client.compile_stablehlo(&module)?.run(&[x])?;
    assert_eq!(ys[0].to_vec::<f32>()?, [3., 2.]);
    assert_eq!(ys[1].to_vec::<i64>()?, [1, 0]);
    Ok(())
}
