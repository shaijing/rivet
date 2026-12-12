#![cfg(feature = "autograd")]
use rivet_core::{
    DType, Device, Result, Tensor,
    autograd::{Primitive, PrimitiveRegistry, PrimitiveTransform::*, TensorSpec, make_ir},
};

#[test]
fn builtin_queries_check_the_exact_attributes_and_signature() -> Result<()> {
    let registry = PrimitiveRegistry::new();
    for dtype in [DType::F32, DType::F64, DType::I64] {
        let x = Tensor::ones(2, dtype, &Device::Cpu)?;
        let input = [TensorSpec::of(&x)];
        for op in [
            Primitive::Sum(vec![0], false),
            Primitive::Sum(vec![1], false),
            Primitive::Neg,
        ] {
            let answer = registry.query(&op, &input, Execute)?;
            let result = op.execute(&[&x]);
            assert_eq!(answer.supported(), result.is_ok());
            assert_eq!(answer.name, op.name());
            assert_eq!(answer.version, 1);
            if let Ok(value) = result {
                assert_eq!(answer.outputs, [TensorSpec::of(&value)]);
                let program = make_ir(|xs| Ok(vec![xs[0].bind(op.clone(), &[&xs[0]])?]), &input)?;
                assert_eq!(
                    registry.query(&op, &input, Grad)?.supported(),
                    program.grad().is_ok()
                );
                assert_eq!(
                    registry.query(&op, &input, Linearize)?.supported(),
                    program.linearize().is_ok()
                );
            } else {
                assert!(!answer.restriction.unwrap().is_empty());
                assert!(answer.outputs.is_empty());
            }
        }
    }
    let literal = Primitive::Scalar(1., DType::F64);
    assert!(registry.query(&literal, &[], Infer)?.supported());
    assert!(!registry.query(&Primitive::Add, &[], Execute)?.supported());
    Ok(())
}

#[test]
fn registered_decomposition_replays_checks_versions_and_runs_transforms() -> Result<()> {
    let mut registry = PrimitiveRegistry::new();
    let x = Tensor::from_vec(vec![2., 3.], 2, &Device::Cpu)?;
    let args = std::slice::from_ref(&x);
    let specs = [TensorSpec::of(&x)];
    let p = make_ir(
        |xs| Ok(vec![xs[0].square()?.add(&xs[0])?.sum_all()?]),
        &specs,
    )?;
    let id = registry.register("quadratic", 1, p.clone())?;
    let mut foreign = PrimitiveRegistry::new();
    let other = foreign.register("quadratic", 1, p.clone())?;
    assert_ne!(id.identity(), other.identity());
    assert!(registry.resolve(&other).is_err());
    assert!(registry.register("quadratic", 1, p).is_err());
    assert!(!registry.query(&id, &[], Execute)?.supported());
    for transform in [Infer, Execute, Linearize, Jvp, Vjp, Grad, Vmap, Compile] {
        let answer = registry.query(&id, &specs, transform)?;
        assert!(answer.supported(), "{answer:?}");
        assert_eq!(
            answer.outputs,
            [TensorSpec::new((), DType::F64, Device::Cpu)?]
        );
    }
    let lowered = make_ir(|xs| registry.resolve(&id)?.replay(xs), &specs)?;
    let direction = Tensor::ones(2, DType::F64, &Device::Cpu)?;
    let seed = Tensor::full(2., (), &Device::Cpu)?;
    let (y, linear) = lowered.linearize()?.run(args)?;
    assert_eq!(y[0].to_scalar::<f64>()?, 18.);
    assert_eq!(
        linear.apply(std::slice::from_ref(&direction))?[0].to_scalar::<f64>()?,
        12.
    );
    assert_eq!(
        linear.transpose()?.apply(std::slice::from_ref(&seed))?[0].to_vec1::<f64>()?,
        [10., 14.]
    );
    assert_eq!(
        lowered.jvp()?.run(&[x.clone(), direction])?[1].to_scalar::<f64>()?,
        12.
    );
    assert_eq!(
        lowered.vjp()?.run(&[x.clone(), seed])?[0].to_vec1::<f64>()?,
        [10., 14.]
    );
    assert_eq!(lowered.grad()?.run(args)?[0].to_vec1::<f64>()?, [5., 7.]);
    assert_eq!(
        lowered
            .vmap(2, &[Some(0)], &[Some(0)])?
            .run(&[x.broadcast_as([2, 2])?])?[0]
            .to_vec1::<f64>()?,
        [18., 18.]
    );
    assert_eq!(lowered.compile()?.run(args)?[0].to_scalar::<f64>()?, 18.);
    let replacement = make_ir(|xs| Ok(vec![xs[0].sum_all()?]), &specs)?;
    let new = registry.register("quadratic", 2, replacement)?;
    assert_eq!(id.identity(), new.identity());
    assert!(registry.query(&id, &specs, Execute).is_err());
    assert!(registry.resolve(&id).is_err());
    assert_eq!(
        registry.resolve(&new)?.run(args)?[0].to_scalar::<f64>()?,
        5.
    );
    assert_eq!(lowered.run(args)?[0].to_scalar::<f64>()?, 18.);
    Ok(())
}

#[test]
fn activity_is_structural_and_separate_from_rule_support() -> Result<()> {
    use rivet_core::autograd::PrimitiveTangent::*;
    let mut registry = PrimitiveRegistry::new();
    let inputs = vec![TensorSpec::new((), DType::F64, Device::Cpu)?; 3];
    let rule = make_ir(
        |xs| {
            let sum = xs[0].add(&xs[1])?;
            Ok(vec![sum.stop_gradient()?, xs[0].square()?])
        },
        &inputs,
    )?;
    let id = registry.register("pair", 1, rule)?;
    let answer = registry.query(&id, &inputs, Grad)?;
    assert_eq!(answer.input_tangents, [Active, Zero, Unused]);
    assert!(!answer.supported());
    let integer = TensorSpec::new(2, DType::I64, Device::Cpu)?;
    let unsupported = registry.query(&Primitive::Neg, &[integer], Jvp)?;
    assert_eq!(unsupported.input_tangents, [NoTangent]);
    assert!(!unsupported.supported());
    Ok(())
}
