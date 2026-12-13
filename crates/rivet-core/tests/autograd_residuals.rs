use rivet_core::{DType, Device, Result, Tensor, autograd::*};
const CPU: Device = Device::Cpu;
fn scalar(x: f64) -> Result<Tensor> {
    Tensor::full(x, (), &CPU)
}
#[test]
fn forwarding_and_recomputation_share_the_verified_transpose() -> Result<()> {
    let x = scalar(2.)?;
    let p = make_ir(|a| Ok(vec![a[0].square()?.exp()?]), &[TensorSpec::of(&x)])?;
    let all = p.linearize()?;
    let schema = all.residual_schema();
    assert_eq!(
        schema.saved().iter().map(|r| r.source).collect::<Vec<_>>(),
        [ResidualSource::Input(0), ResidualSource::Output(0)]
    );
    assert_eq!(schema.activation_bytes(), 8);
    assert_eq!(schema.saved_bytes(), 16);
    let args = std::slice::from_ref(&x);
    let (outputs, map) = all.run(args)?;
    assert_eq!(map.residuals()[0].id(), x.id());
    assert_eq!(map.residuals()[1].id(), outputs[0].id());
    for policy in [
        RematPolicy::SaveAll,
        RematPolicy::SaveExpensiveOps,
        RematPolicy::SaveMatmul,
        RematPolicy::RecomputeAll,
        RematPolicy::MemoryBudget(0),
        RematPolicy::MemoryBudget(8),
    ] {
        let pair = p.linearize_with_policy(policy)?;
        let schema = pair.residual_schema();
        let (_, map) = pair.run(args)?;
        assert_eq!(schema.specs(), map.program().residual_specs());
        assert_eq!(
            map.program().residual_uses(),
            schema
                .saved()
                .iter()
                .map(|r| r.consumers.clone())
                .collect::<Vec<_>>()
        );
        if matches!(
            policy,
            RematPolicy::RecomputeAll | RematPolicy::MemoryBudget(0) | RematPolicy::SaveMatmul
        ) {
            assert_eq!(map.residual_bytes(), 8);
            assert_eq!(schema.activation_bytes(), 0);
            assert!(matches!(
                schema.recomputed()[0].source,
                ResidualSource::Recomputed(_)
            ));
        }
        let expected = 4. * 4f64.exp();
        for m in [map.clone(), map.transpose()?, map.transpose()?.transpose()?] {
            assert_eq!(m.apply(&[scalar(1.)?])?[0].to_scalar::<f64>()?, expected);
            assert_eq!(
                m.apply_batched(&[Tensor::ones(3, DType::F64, &CPU)?], 2)?[0].to_vec::<f64>()?,
                [expected; 3]
            );
        }
        let ir = p.linearize_ir_with_policy(policy)?;
        assert_eq!(ir.grad(args)?[0].to_scalar::<f64>()?, expected);
        assert_eq!(
            p.grad_with_policy(policy)?.run(args)?[0].to_scalar::<f64>()?,
            expected
        );
    }
    Ok(())
}
#[test]
fn symbolic_matrix_directions_preserve_ieee_values() -> Result<()> {
    let a = Tensor::ones([2, 2], DType::F64, &CPU)?;
    let b = Tensor::full(f64::INFINITY, [2, 2], &CPU)?;
    let p = make_ir(
        |x| Ok(vec![x[0].matmul(&x[1])?]),
        &[TensorSpec::of(&a), TensorSpec::of(&b)],
    )?;
    let (_, m) = p.linearize()?.run(&[a.clone(), b])?;
    use Tangent::{Value, Zero};
    assert!(matches!(
        m.apply_symbolic(&[Zero, Zero])?.as_slice(),
        [Zero]
    ));
    assert!(matches!(
        m.transpose()?.apply_symbolic(&[Zero])?.as_slice(),
        [Zero, Zero]
    ));
    let live = Value(a.clone());
    let result = m.apply_symbolic(&[Zero, live.clone()])?;
    let Value(v) = &result[0] else {
        panic!("missing matrix result")
    };
    assert_eq!(v.to_vec::<f64>()?, [2.; 4]);
    let result = m.apply_symbolic(&[Value(a.zeros_like()?), live])?;
    let Value(v) = &result[0] else {
        panic!("missing concrete result")
    };
    assert!(v.to_vec::<f64>()?.iter().all(|v| v.is_nan()));
    Ok(())
}
