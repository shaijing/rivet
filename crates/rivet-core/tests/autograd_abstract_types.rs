use rivet_core::{DType, Device, Result, Tensor, autograd::*};
const CPU: Device = Device::Cpu;
#[test]
fn portable_numeric_types() -> Result<()> {
    for dtype in [
        DType::U8,
        DType::U32,
        DType::I16,
        DType::I32,
        DType::I64,
        DType::F16,
        DType::BF16,
        DType::F32,
        DType::F64,
    ] {
        let x = Tensor::from_slice(&[2i64, 3], 2, &CPU)?.to_dtype(dtype)?;
        let p = make_ir(
            |a| Ok(vec![a[0].add(&a[0].constant(&x)?)?.square()?]),
            &[TensorSpec::of(&x)],
        )?;
        let y = p.freeze(true)?.run(&[x.clone()])?;
        assert_eq!(y[0].dtype(), dtype);
        assert_eq!(y[0].to_dtype(DType::I64)?.to_vec::<i64>()?, [16, 36]);
        if dtype.is_float() {
            let p = make_ir(
                |a| Ok(vec![a[0].square()?.sum_all()?]),
                &[TensorSpec::of(&x)],
            )?;
            assert_eq!(
                p.grad()?.run(&[x])?[0]
                    .to_dtype(DType::I64)?
                    .to_vec::<i64>()?,
                [4, 6]
            );
        }
    }
    Ok(())
}
#[test]
fn discrete_bounds_are_exact() -> Result<()> {
    let c = Tensor::full(2f64, (), &CPU)?;
    let n = Tensor::full((1i64 << 55) + 3, (), &CPU)?;
    let inputs = [c.clone(), n.clone()];
    let specs = inputs.each_ref().map(TensorSpec::of);
    let body = make_ir(
        |x| Ok(vec![x[1].add(&x[1])?]),
        &[specs[1].clone(), specs[0].clone()],
    )?;
    let p = make_ir(
        |a| {
            Ok(vec![a[0].dynamic_fori_loop(
                &a[0].integer(1 << 55, DType::I64)?,
                &a[1],
                &body,
                3,
            )?])
        },
        &specs,
    )?;
    assert_eq!(p.freeze(true)?.run(&inputs)?[0].to_scalar::<f64>()?, 16.);
    let dx = p.grad()?.run(&inputs)?;
    assert_eq!(dx[0].to_scalar::<f64>()?, 8.);
    assert_eq!(dx[1].to_scalar::<i64>()?, 0);
    Ok(())
}

#[test]
fn compact_directions_skip_integer_inputs_and_outputs() -> Result<()> {
    let x = Tensor::full(2f64, (), &CPU)?;
    let i = Tensor::full(3i64, (), &CPU)?;
    let p = make_ir(
        |a| Ok(vec![a[0].mul(&a[1])?, a[1].clone()]),
        &[TensorSpec::of(&x), TensorSpec::of(&i)],
    )?;
    let seed = Tensor::full(4f64, (), &CPU)?;
    let jvp = p.jvp_compact()?;
    let args = [x, i, seed];
    let y = jvp.run(&args)?;
    assert_eq!(y.len(), 3);
    assert_eq!(y[2].to_scalar::<f64>()?, 12.);
    let dx = p.vjp_compact()?.run(&args)?;
    assert_eq!(dx.len(), 1);
    assert_eq!(dx[0].to_scalar::<f64>()?, 12.);
    assert!(matches!(p.values()[1].ty.tangent(), TangentType::Float0(_)));
    Ok(())
}

#[test]
fn bind_symbolic_matmul_and_replan_slots() -> Result<()> {
    let x = TensorSpec::new([2, 3], DType::F64, CPU)?;
    let w = TensorSpec::new([3, 4], DType::F64, CPU)?;
    let p = make_ir(|a| Ok(vec![a[0].matmul(&a[1])?.square()?]), &[x, w.clone()])?;
    let b = DimExpr::from("B");
    let poly = p.polymorphic(
        &[
            ShapeExpr(vec![b.clone(), 3.into()]),
            ShapeExpr::concrete(&[3, 4]),
        ],
        &[ShapeConstraint::Divisible(b, 2)],
    )?;
    let inputs = [TensorSpec::new([6, 3], DType::F64, CPU)?, w.clone()];
    assert_eq!(poly.bind(&inputs)?["B"], 6);
    assert_eq!(
        poly.specialize(&inputs)?.output_specs()[0].shape.dims(),
        [6, 4]
    );
    assert_eq!(
        poly.memory_plan(&inputs)?.into_iter().max(),
        Some(6 * 4 * 8)
    );
    assert!(
        poly.bind(&[TensorSpec::new([5, 3], DType::F64, CPU)?, w])
            .is_err()
    );
    Ok(())
}
