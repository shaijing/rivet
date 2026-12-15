use rivet_core::{
    DType, Device, Result, Tensor,
    autograd::{Primitive, TensorSpec, linearize_many, make_ir},
};

fn scalar(value: f64, dtype: DType) -> Result<Tensor> {
    Tensor::full(value, (), &Device::Cpu)?.to_dtype(dtype)
}

fn check(value: &Tensor, expected: f64, dtype: DType) -> Result<()> {
    assert_eq!(value.dtype(), dtype);
    let actual = value.to_dtype(DType::F64)?.to_scalar::<f64>()?;
    let tolerance = if dtype == DType::F32 { 2e-6 } else { 2e-14 };
    assert!(
        (actual - expected).abs() <= tolerance * expected.abs(),
        "{actual} != {expected}"
    );
    Ok(())
}

#[test]
fn diagonal_coefficients_in_both_directions() -> Result<()> {
    let x = 1.25_f64;
    let s = 1. / (1. + (-x).exp());
    for (op, slope) in [
        (Primitive::Sin, x.cos()),
        (Primitive::Cos, -x.sin()),
        (Primitive::Exp, x.exp()),
        (Primitive::Log, x.recip()),
        (Primitive::Tanh, x.cosh().powi(-2)),
        (Primitive::Sigmoid, s * (1. - s)),
        (Primitive::Sqrt, 0.5 / x.sqrt()),
        (Primitive::Powf(-1.5), -1.5 * x.powf(-2.5)),
        (Primitive::Powf(0.), 0.),
        (Primitive::Powf(1.), 1.),
    ] {
        for dtype in [DType::F32, DType::F64] {
            let xs = [scalar(x, dtype)?];
            let direction = [scalar(3., dtype)?];
            let seed = [scalar(-2., dtype)?];
            let program = make_ir(
                |a| Ok(vec![a[0].bind(op.clone(), &[&a[0]])?]),
                &[TensorSpec::of(&xs[0])],
            )?;
            let (_, staged) = program.linearize()?.run(&xs)?;
            let (_, push) = linearize_many(|a| Ok(vec![op.execute(&[&a[0]])?]), &xs)?;
            for map in [push.verified()?, staged] {
                check(&map.apply(&direction)?[0], 3. * slope, dtype)?;
                let reverse = map.transpose()?;
                check(&reverse.apply(&seed)?[0], -2. * slope, dtype)?;
                check(
                    &reverse.transpose()?.apply(&direction)?[0],
                    3. * slope,
                    dtype,
                )?;
            }
        }
    }
    Ok(())
}

#[test]
fn binary_partials_and_mean() -> Result<()> {
    let x = 2_f64;
    let b = 3_f64;
    for dtype in [DType::F32, DType::F64] {
        let xs = [
            Tensor::full(x, 2, &Device::Cpu)?.to_dtype(dtype)?,
            scalar(b, dtype)?,
        ];
        let ds = [
            Tensor::from_vec(vec![1., 3.], 2, &Device::Cpu)?.to_dtype(dtype)?,
            scalar(-1., dtype)?,
        ];
        let specs = xs.each_ref().map(TensorSpec::of);
        for (op, dx, db) in [
            (Primitive::Div, 1. / b, -x / (b * b)),
            (Primitive::Pow, b * x.powf(b - 1.), x.powf(b) * x.ln()),
        ] {
            let p = make_ir(
                |a| Ok(vec![a[0].bind(op.clone(), &[&a[0], &a[1]])?.mean_all()?]),
                &specs,
            )?;
            let (_, staged) = p.linearize()?.run(&xs)?;
            let (_, push) =
                linearize_many(|a| Ok(vec![op.execute(&[&a[0], &a[1]])?.mean(0)?]), &xs)?;
            for map in [push.verified()?, staged] {
                check(&map.apply(&ds)?[0], 2. * dx - db, dtype)?;
                let gradients = map.transpose()?.apply(&[scalar(2., dtype)?])?;
                check(&gradients[0].sum_all()?, 2. * dx, dtype)?;
                check(&gradients[1], 2. * db, dtype)?;
            }
        }
    }
    Ok(())
}

#[test]
fn output_dependent_and_trivial_partials_avoid_recomputation() -> Result<()> {
    let spec = TensorSpec::new(3, DType::F64, Device::Cpu)?;
    let exp = make_ir(|x| Ok(vec![x[0].exp()?]), std::slice::from_ref(&spec))?;
    let pair = exp.linearize()?;
    let primal = pair.primal();
    assert_eq!(primal.instructions().len(), 1);
    assert_eq!(primal.outputs().len(), 2);
    assert_eq!(primal.outputs()[0], primal.outputs()[1]);

    for power in [0., 1.] {
        let p = make_ir(|x| Ok(vec![x[0].powf(power)?]), std::slice::from_ref(&spec))?;
        assert!(p.linearize()?.linear().residual_specs().is_empty());
        assert!(
            p.jvp()?
                .instructions()
                .iter()
                .all(|i| !matches!(i.op, Primitive::Mul))
        );
    }
    Ok(())
}
