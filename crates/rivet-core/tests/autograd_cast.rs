use rivet_core::{
    BackendOp, DType, Device, Error, Result, Tensor,
    autograd::{AutogradErrorKind, Primitive, TensorSpec, grad, linearize, make_ir, no_grad, vjp},
};

const CPU: Device = Device::Cpu;

#[test]
fn cast_changes_direction_type_and_restores_cotangent_type() -> Result<()> {
    for (from, to) in [(DType::F32, DType::F64), (DType::F64, DType::F32)] {
        let x = Tensor::arange(1f64, 7., &CPU)?
            .reshape([3, 2])?
            .to_dtype(from)?
            .t()?;
        let dy = Tensor::full(3f64, [2, 3], &CPU)?.to_dtype(to)?;
        let p = make_ir(|a| Ok(vec![a[0].to_dtype(to)?]), &[TensorSpec::of(&x)])?;
        assert!(CPU.supports_backward_order(BackendOp::Cast, from, 3));
        let (_, push) = linearize(|t| t.to_dtype(to), &x)?;
        let (_, pull) = vjp(|t| t.to_dtype(to), &x)?;
        assert_eq!(pull.apply(&dy)?.dtype(), from);
        let (y, staged) = p.linearize()?.run(std::slice::from_ref(&x))?;
        assert_eq!(y[0].dtype(), to);
        for map in [p.verify_linear()?, push.verified()?, staged] {
            assert_eq!(map.program().instructions(), ["cast"]);
            assert!(map.residuals().is_empty());
            let transpose = map.transpose()?;
            let dx = transpose.apply(std::slice::from_ref(&dy))?;
            assert_eq!(dx[0].dtype(), from);
            assert_eq!(dx[0].to_dtype(DType::F64)?.to_vec::<f64>()?, [3.; 6]);
            for m in [map, transpose.transpose()?] {
                let value = m.apply(std::slice::from_ref(&x))?;
                assert_eq!(value[0].dtype(), to);
                assert_eq!(
                    value[0].to_dtype(DType::F64)?.to_vec::<f64>()?,
                    [1., 3., 5., 2., 4., 6.]
                );
            }
        }
        let mapped = p.vmap(0, &[Some(1)], &[Some(-1)])?;
        let result = mapped.run(&[Tensor::zeros([2, 0, 3], from, &CPU)?])?;
        assert_eq!(result[0].dims(), [2, 3, 0]);
        assert_eq!(result[0].dtype(), to);
    }
    Ok(())
}

#[test]
fn rounding_survives_optimization_and_higher_derivatives() -> Result<()> {
    let x = Tensor::full(1. + 2f64.powi(-25), (), &CPU)?;
    let loss = |v: &Tensor| v.to_dtype(DType::F32)?.square()?.to_dtype(DType::F64);
    assert_eq!(grad(loss)(&x)?.to_scalar::<f64>()?, 2.);
    assert_eq!(grad(grad(loss))(&x)?.to_scalar::<f64>()?, 2.);
    let p = make_ir(
        |a| {
            Ok(vec![
                a[0].to_dtype(DType::F32)?.square()?.to_dtype(DType::F64)?,
                a[0].to_dtype(DType::F64)?,
            ])
        },
        &[TensorSpec::of(&x)],
    )?
    .optimized()?;
    let values = p.run(std::slice::from_ref(&x))?;
    assert_eq!(values[0].to_scalar::<f64>()?, 1.);
    assert_eq!(values[1].to_scalar::<f64>()?, x.to_scalar::<f64>()?);
    #[cfg(target_os = "linux")]
    {
        let native = p.compile()?.run(std::slice::from_ref(&x))?;
        assert_eq!(native[0].to_scalar::<f64>()?, 1.);
        assert_eq!(native[1].to_scalar::<f64>()?, x.to_scalar::<f64>()?);
    }
    Ok(())
}

#[test]
fn cast_preserves_half_and_integer_recording_boundaries() -> Result<()> {
    let x = Tensor::ones(2, DType::F32, &CPU)?.require_grad()?;
    assert!(x.to_dtype(DType::F32)?.requires_grad());
    assert!(!no_grad(|| x.to_dtype(DType::F64))?.requires_grad());
    for dtype in [DType::F16, DType::BF16, DType::U8, DType::I64] {
        assert!(
            matches!(x.to_dtype(dtype),Err(Error::Autograd(e)) if e.kind==AutogradErrorKind::BackwardUnsupported)
        );
        let output = Primitive::Cast(dtype).infer(&[&TensorSpec::of(&x)])?;
        assert_eq!(output.dtype, dtype);
        assert_eq!(output.value_type().has_tensor_tangent(), dtype.is_float());
        assert_eq!(x.detach().to_dtype(dtype)?.dtype(), dtype);
    }
    x.to_dtype(DType::F64)?.square()?.sum_all()?.backward()?;
    assert_eq!(x.grad()?.unwrap().to_vec::<f32>()?, [2., 2.]);
    Ok(())
}
