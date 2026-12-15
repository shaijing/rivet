//! Check the staged and eager interfaces independently of the catalogue.
use rivet_core::{
    DType, Device, Result, Tensor,
    ir::{Expr, MatrixFunction, Primitive, PrimitiveRegistry, TensorSpec, make_ir},
};

const CPU: Device = Device::Cpu;

#[test]
fn every_cpu_backward_entry_has_a_staged_route() -> Result<()> {
    let registry = PrimitiveRegistry::new();
    for dtype in [DType::F32, DType::F64] {
        for row in registry.operation_catalog(&CPU, dtype, 1)? {
            if row.backward == Some(true) {
                assert!(!row.rules.is_empty(), "missing IR route for {}", row.name());
            }
        }
    }
    Ok(())
}

#[test]
fn linearization_accumulates_overlapping_windows() -> Result<()> {
    let x = Tensor::from_slice(&[1., 2., 3., 4.], 4, &CPU)?;
    let program = make_ir(
        |args| {
            let w = args[0].unfold(0, 3, 1)?;
            Ok(vec![Expr::cat(&[&w, &w], 0)?.sum_all()?])
        },
        &[TensorSpec::of(&x)],
    )?;
    let (value, map) = program.linearize()?.run(&[x])?;
    assert_eq!(value[0].to_scalar::<f64>()?, 30.);
    let dx = map
        .transpose()?
        .apply(&[Tensor::ones((), DType::F64, &CPU)?])?;
    assert_eq!(dx[0].to_vec::<f64>()?, [2., 4., 4., 2.]);
    Ok(())
}

#[test]
fn factor_calls_are_symbolic_and_check_direction_shapes() -> Result<()> {
    let m = TensorSpec::new([2, 2], DType::F64, CPU)?;
    let p = make_ir(|a| Ok(vec![a[0].inverse()?]), std::slice::from_ref(&m))?;
    let push = p.jvp()?;
    assert!(
        push.instructions()
            .iter()
            .any(|i| matches!(i.op, Primitive::FactorJvp(MatrixFunction::Inverse)))
    );
    assert!(
        p.vjp()?
            .instructions()
            .iter()
            .any(|i| matches!(i.op, Primitive::FactorVjp(MatrixFunction::Inverse)))
    );
    assert!(push.jvp().is_err());
    let wrong = TensorSpec::new(2, DType::F64, CPU)?;
    assert!(
        Primitive::FactorJvp(MatrixFunction::Inverse)
            .infer(&[&m, &wrong])
            .is_err()
    );
    let a = Tensor::from_slice(&[2., 0., 0., 4.], [2, 2], &CPU)?;
    let eye = Tensor::eye(2, 2, 0, DType::F64, &CPU)?;
    let result = push.run(&[a, eye])?;
    assert_eq!(result[1].to_vec::<f64>()?, [-0.25, 0., 0., -0.0625]);
    Ok(())
}
