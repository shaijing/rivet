use rivet_core::{
    DType, Device, Result, Tensor,
    autograd::{TensorSpec, make_ir, vjp_many},
};

const CPU: Device = Device::Cpu;

#[test]
fn tensor_power_signed_zero_matches_reverse_linear_and_native() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let inputs = [
            Tensor::from_slice(
                &[
                    0f64,
                    -0.,
                    0.,
                    0.,
                    2.,
                    -2.,
                    -1e-310,
                    f64::NAN,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                ],
                10,
                &CPU,
            )?
            .to_dtype(dtype)?,
            Tensor::from_slice(&[0.5f64, 1., 2., 0., 0., 2., 0., 0., 0., 0.], 10, &CPU)?
                .to_dtype(dtype)?,
        ];
        let seed = [Tensor::full(1f64, (), &CPU)?.to_dtype(dtype)?];
        let (_, pull) = vjp_many(|xs| Ok(vec![xs[0].pow(&xs[1])?.sum_all()?]), &inputs)?;
        let p = make_ir(
            |xs| Ok(vec![xs[0].pow(&xs[1])?.sum_all()?]),
            &inputs.each_ref().map(TensorSpec::of),
        )?;
        let (_, map) = p.linearize()?.run(&inputs)?;
        let g = p.grad()?;
        for gradients in [
            pull.apply(&seed)?,
            map.transpose()?.apply(&seed)?,
            g.run(&inputs)?,
            g.compile()?.run(&inputs)?,
        ] {
            let dx = gradients[0].to_dtype(DType::F64)?.to_vec::<f64>()?;
            let dy = gradients[1].to_dtype(DType::F64)?.to_vec::<f64>()?;
            assert_eq!(dx, &[f64::INFINITY, 1., 0., 0., 0., -4., 0., 0., 0., 0.]);
            assert_eq!(&dy[..4], &[0., 0., 0., f64::NEG_INFINITY]);
            assert!((dy[4] - 2f64.ln()).abs() < 1e-7);
            assert!(dy[5].is_nan());
            assert!(dy[6].is_nan() || (dtype == DType::F32 && dy[6] == f64::NEG_INFINITY));
            assert!(dy[7].is_nan());
            assert_eq!(dy[8], f64::INFINITY);
            assert!(dy[9].is_nan());
        }
    }
    Ok(())
}

#[test]
fn broadcast_zero_bases_do_not_contaminate_shared_exponent() -> Result<()> {
    let inputs = [
        Tensor::from_slice(&[0f64, 2.], [2, 1], &CPU)?,
        Tensor::from_slice(&[1f64, 2., 3.], 3, &CPU)?,
    ];
    let p = make_ir(
        |xs| Ok(vec![xs[0].pow(&xs[1])?.sum_all()?]),
        &inputs.each_ref().map(TensorSpec::of),
    )?
    .grad()?;
    for gradients in [p.run(&inputs)?, p.compile()?.run(&inputs)?] {
        assert_eq!(gradients[0].to_vec::<f64>()?, &[1., 17.]);
        assert_eq!(
            gradients[1].to_vec::<f64>()?,
            &[2. * 2f64.ln(), 4. * 2f64.ln(), 8. * 2f64.ln()]
        );
    }
    Ok(())
}

#[test]
fn rounded_activations_retain_slope_and_curvature() -> Result<()> {
    use rivet_core::autograd::grad;
    for (op, x, scale) in [
        (Tensor::sigmoid as fn(&Tensor) -> Result<Tensor>, 40f64, 1.),
        (Tensor::tanh, 20., 2.),
    ] {
        let input = Tensor::full(x, (), &CPU)?;
        let first = grad(op)(&input)?.to_scalar::<f64>()?;
        let second = grad(grad(op))(&input)?.to_scalar::<f64>()?;
        let third = grad(grad(grad(op)))(&input)?.to_scalar::<f64>()?;
        let exact = scale * scale * (-40f64).exp();
        assert!((first / exact - 1.).abs() < 1e-14);
        assert!((second / exact + scale).abs() < 1e-14);
        assert!((third / exact - scale * scale).abs() < 1e-14);
    }
    Ok(())
}

#[test]
fn zero_exponent_shared_by_subnormal_bases() -> Result<()> {
    let inputs = [
        Tensor::from_slice(&[1e-310f64, f64::from_bits(1), 2.], 3, &CPU)?,
        Tensor::full(0f64, (), &CPU)?,
    ];
    let seed = [Tensor::full(1f64, (), &CPU)?];
    let (_, pull) = vjp_many(
        |xs| Ok(vec![xs[0].broadcast_pow(&xs[1])?.sum_all()?]),
        &inputs,
    )?;
    let p = make_ir(
        |xs| Ok(vec![xs[0].pow(&xs[1])?.sum_all()?]),
        &inputs.each_ref().map(TensorSpec::of),
    )?;
    let (_, map) = p.linearize()?.run(&inputs)?;
    let g = p.grad()?;
    let expected = 1e-310f64.ln() + f64::from_bits(1).ln() + 2f64.ln();
    for gradients in [
        pull.apply(&seed)?,
        map.transpose()?.apply(&seed)?,
        g.run(&inputs)?,
        g.compile()?.run(&inputs)?,
    ] {
        assert_eq!(gradients[0].to_vec::<f64>()?, [0.; 3]);
        assert!((gradients[1].to_scalar::<f64>()? - expected).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn zero_exponent_preserves_mixed_partial() -> Result<()> {
    let inputs = [Tensor::full(4f64, (), &CPU)?, Tensor::full(0f64, (), &CPU)?];
    let p = make_ir(
        |xs| {
            let dx = xs[0].pow(&xs[1])?.grad_wrt(&xs[..1])?.remove(0);
            dx.grad_wrt(&xs[1..])
        },
        &inputs.each_ref().map(TensorSpec::of),
    )?;
    for result in [p.run(&inputs)?, p.compile()?.run(&inputs)?] {
        assert_eq!(result[0].to_scalar::<f64>()?, 0.25);
    }
    Ok(())
}
