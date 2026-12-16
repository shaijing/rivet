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
    let discrete = registry.query(&Primitive::Neg, &[integer], Jvp)?;
    assert_eq!(discrete.input_tangents, [Float0]);
    assert!(discrete.supported());
    Ok(())
}

#[test]
fn unified_definition_dispatch_and_matrix() -> Result<()> {
    use rivet_core::autograd::{
        BatchingRule, LinearizeRule, PartialEvalPolicy, PrimitiveDefinition, VmapRandomness,
    };
    let mut r = PrimitiveRegistry::new();
    let x = Tensor::full(3f64, (), &Device::Cpu)?;
    let spec = TensorSpec::of(&x);
    let add = Primitive::from_name("add").expect("registered unit operation");
    assert_eq!(add.rule().linearize, LinearizeRule::Direct);
    assert_eq!(add.rule().batching, BatchingRule::Binary);
    let binary = [spec.clone(), spec.clone()];
    let d = r.definition(&add, &binary)?;
    assert_eq!(d.abstract_eval(), [spec.value_type()]);
    assert_eq!(
        d.execute(&[x.clone(), x.clone()])?[0].to_scalar::<f64>()?,
        6.
    );
    assert!(d.matrix().iter().all(|answer| answer.supported()));
    let body = make_ir(|a| Ok(vec![a[0].square()?]), std::slice::from_ref(&spec))?;
    let rule = make_ir(
        |a| Ok(vec![a[0].mul(&a[1])?.mul(&a[0].scalar(3.)?)?]),
        &binary,
    )?;
    let id = r.register_primitive(
        PrimitiveDefinition::new("square", 1, body.clone())?.with_jvp(&rule)?,
    )?;
    let d = r.get(&id)?;
    let args = std::slice::from_ref(&x);
    assert!(d.effects().is_empty());
    assert_eq!(
        d.linearize()?.run(args)?.1.apply(args)?[0].to_scalar::<f64>()?,
        27.
    );
    let batch = d.vmap(2, &[Some(0)], &[Some(0)], VmapRandomness::Error)?;
    assert_eq!(
        batch.run(&[x.broadcast_as(2)?])?[0].to_vec::<f64>()?,
        [9., 9.]
    );
    let split = d.partial_eval(&[false], &PartialEvalPolicy::Recompute)?;
    assert_eq!(split.run(args)?[0].to_scalar::<f64>()?, 9.);
    let old = make_ir(|a| d.replay(a), std::slice::from_ref(&spec))?;
    let new =
        r.register_primitive(PrimitiveDefinition::new("square", 2, body)?.with_vjp(&rule, false)?)?;
    assert!(r.get(&id).is_err());
    let d = r.get(&new)?;
    assert!(d.query(Vjp).supported());
    assert!(!d.query(Jvp).supported());
    assert!(!d.query(Jet).supported());
    assert_eq!(old.grad()?.run(args)?[0].to_scalar::<f64>()?, 9.);
    Ok(())
}

#[test]
fn backend_overrides_are_scoped_by_semantics_and_identity() -> Result<()> {
    use rivet_core::autograd::{BackendExecutable, BackendRegistry, BackendTarget};
    let mut primitives = PrimitiveRegistry::new();
    let mut backends = BackendRegistry::default();
    let specs = [TensorSpec::new((), DType::F64, Device::Cpu)?];
    let d = primitives.definition(&Primitive::Powf(2.), &specs)?;
    let other = primitives.definition(&Primitive::Powf(3.), &specs)?;
    let alt = make_ir(|a| Ok(vec![a[0].square()?]), &specs)?;
    let cached = backends.compile_primitive("interpreter", &d, &BackendTarget::Cpu)?;
    let BackendExecutable::Interpreter(cached) = cached else {
        unreachable!()
    };
    backends.register_lowering("interpreter", &d, &alt)?;
    assert_eq!(
        backends.lower("native", &d)?.fingerprint()?,
        cached.fingerprint()?
    );
    assert_eq!(
        backends.lower("interpreter", &other)?.fingerprint()?,
        other.program().freeze(false)?.fingerprint()?
    );
    let BackendExecutable::Interpreter(next) =
        backends.compile_primitive("interpreter", &d, &BackendTarget::Cpu)?
    else {
        unreachable!()
    };
    assert_ne!(next.fingerprint()?, cached.fingerprint()?);
    assert_eq!(backends.cache_size(), 2);
    let key = primitives.register("square", 1, d.program().clone())?;
    let ext = primitives.get(&key)?;
    assert_eq!(
        backends.lower("interpreter", ext)?.fingerprint()?,
        cached.fingerprint()?
    );
    Ok(())
}

#[test]
fn declaration_matrix_is_complete_and_current() {
    let registry = PrimitiveRegistry::new();
    let rows = registry.capability_matrix();
    let mut seen = std::collections::HashSet::new();
    for row in rows {
        assert!(seen.insert((row.name, row.rules.arity)));
        assert!(!row.name.is_empty());
        assert_ne!(row.rules.version, 0);
        for &transform in rivet_core::ir::PrimitiveTransform::MATRIX {
            if let Some(reason) = row.restriction(transform) {
                assert!(!reason.is_empty());
            }
        }
    }
    assert_eq!(
        registry.matrix_markdown(),
        include_str!("../../../docs/autograd/primitive-rules.md")
    );
}

#[test]
fn coverage_and_documentation_follow_the_probe_catalog() -> Result<()> {
    use rivet_core::ir::PrimitiveTransform as T;
    let registry = PrimitiveRegistry::new();
    let reference = registry.matrix_markdown();
    let mut names = std::collections::HashSet::new();
    for &t in T::ALL {
        assert!(names.insert(t.name()));
        assert_eq!(t.name().parse::<T>()?, t);
        assert_eq!(T::MATRIX.contains(&t), t != T::Compile);
        assert!(reference.contains(&format!("| `{}` | {} |", t.name(), t.description())));
    }
    let columns = T::MATRIX
        .iter()
        .map(|t| t.name())
        .collect::<Vec<_>>()
        .join(" | ");
    assert!(reference.contains(&format!("| {columns} |")));
    let operations = registry.operation_matrix_markdown(&Device::Cpu, DType::F32, 1)?;
    assert!(operations.contains(&format!("| API | {columns} |")));
    assert_eq!(
        operations,
        include_str!("../../../docs/autograd/operation-catalog.md")
    );
    for row in registry.capability_matrix() {
        assert!(
            row.coverage()
                .eq(T::MATRIX.iter().map(|&t| (t, row.restriction(t))))
        );
        if row.name == "mul" {
            assert_eq!(row.algorithm(T::Jvp), Some("Bilinear"));
            assert_eq!(row.algorithm(T::Linearize), Some("Direct"));
        }
    }
    for row in registry.operation_catalog(&Device::Cpu, DType::F16, 1)? {
        assert!(
            row.coverage()
                .eq(T::MATRIX.iter().map(|&t| (t, row.restriction(t))))
        );
    }
    Ok(())
}
