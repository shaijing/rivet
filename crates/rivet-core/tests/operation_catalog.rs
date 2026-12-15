use rivet_core::{
    Arity, BackendOp, BinaryOp, Category, CmpOp, ConvOptions, DType, Device, Effects,
    Implementation, OpKind, ReduceOp, Result, Tensor, UnaryOp,
    ir::{
        BackendRegistry, Primitive, PrimitiveDefinition, PrimitiveRegistry, PrimitiveTransform,
        TensorSpec, make_ir,
    },
};
use std::collections::HashSet;
const CPU: Device = Device::Cpu;

#[test]
fn complete_cross_layer_join_preserves_each_device_call() -> Result<()> {
    let registry = PrimitiveRegistry::new();
    for dtype in [DType::F32, DType::I64, DType::F16] {
        let rows = registry.operation_catalog(&CPU, dtype, 2)?;
        let device = registry.backend_capabilities(&CPU, dtype, 2)?;
        assert_eq!(device.len(), BackendOp::ALL.len());
        let mut covered = HashSet::new();
        let mut names = HashSet::new();
        for row in &rows {
            covered.insert(row.kind);
            assert!(names.insert(row.name()));
            assert_eq!(OpKind::from_name(row.name()), Some(row.kind));
            let single = registry.operation(row.name(), &CPU, dtype, 2)?;
            assert_eq!(single.kind, row.kind);
            let s = row.kind.schema();
            let staged = !matches!(s.implementation, Implementation::RuntimeOnly)
                && s.category != Category::Structural;
            assert_eq!(!row.rules.is_empty(), staged, "{}", row.name());
            if staged {
                let leaves = row.kind.leaves();
                for k in &leaves {
                    assert!(row.rules.iter().any(|r| r.kind == *k), "missing {k:?}")
                }
                assert!(row.rules.iter().all(|r| leaves.contains(&r.kind)));
            }
        }
        assert_eq!(covered, OpKind::ALL.iter().copied().collect());
        for ((row, op), (name, forward, backward)) in rows.iter().zip(BackendOp::ALL).zip(device) {
            assert_eq!(row.backend, Some(*op));
            assert_eq!(row.name(), name);
            assert_eq!(row.forward, Some(forward));
            assert_eq!(row.backward, Some(backward));
            assert_eq!(op.kind(), row.kind);
        }
        assert!(
            rows[BackendOp::ALL.len()..]
                .iter()
                .all(|r| r.backend.is_none() && r.forward.is_none() && r.backward.is_none())
        );
    }
    assert!(registry.operation("bad", &CPU, DType::F32, 1).is_err());
    assert!(registry.operation_catalog(&CPU, DType::F32, 0).is_err());
    Ok(())
}
#[test]
fn typed_selectors_portable_ops_and_primitive_rules_agree() {
    assert_eq!(OpKind::from(BinaryOp::Add), OpKind::Add);
    assert_eq!(OpKind::from(UnaryOp::Neg), OpKind::Neg);
    assert_eq!(OpKind::from(ReduceOp::Sum), OpKind::Sum);
    assert_eq!(OpKind::from(CmpOp::Lt), OpKind::Less);
    assert_eq!(BackendOp::BroadcastAdd.kind(), Primitive::Add.kind());
    assert_eq!(
        BackendOp::AddScalar.kind().kernel_kind(),
        Some(Primitive::Add.kind())
    );
    assert_eq!(BackendOp::Gather.tensor_arity(), Arity::Fixed(2));
    assert_eq!(BackendOp::Gather.schema().operands, Arity::Fixed(1));
    assert_eq!(
        rivet_core::ir::portable::Op::Matmul.kind().expect("matmul"),
        Primitive::Matmul.kind()
    );
    for rule in PrimitiveRegistry::new().capability_matrix() {
        assert_eq!(rule.kind.name(), rule.name);
        let s = rule.kind.schema();
        if let Some(n) = rule.rules.arity {
            assert!(s.accepts(n, 1), "{}", rule.name)
        }
        if let Some(p) = Primitive::from_name(rule.name) {
            assert_eq!(p.kind(), rule.kind);
            assert!(s.operands.accepts(p.arity()));
        }
        use rivet_core::ir::EffectRule;
        assert_eq!(
            s.effects,
            match rule.rules.effects {
                EffectRule::Pure => Effects::Pure,
                EffectRule::Transfer => Effects::Transfer,
                EffectRule::Guard => Effects::Guard,
                EffectRule::Random => Effects::Random,
                EffectRule::Loop | EffectRule::Branch | EffectRule::Checkpoint => Effects::Nested,
            }
        );
    }
}
#[test]
fn traced_conv_is_validated_as_a_composite() -> Result<()> {
    let specs = [
        TensorSpec::new([1, 2, 4, 4], DType::F64, CPU)?,
        TensorSpec::new([2, 1, 3, 3], DType::F64, CPU)?,
        TensorSpec::new([2], DType::F64, CPU)?,
    ];
    let p = make_ir(
        |a| {
            Ok(vec![a[0].conv2d(
                &a[1],
                Some(&a[2]),
                ConvOptions {
                    padding: [1, 1],
                    groups: 2,
                    ..Default::default()
                },
            )?])
        },
        &specs,
    )?;
    let d = PrimitiveDefinition::decomposition(OpKind::Conv2d, 1, p)?;
    assert!(d.query(PrimitiveTransform::Jvp).supported());
    let frozen = d.program().freeze(true)?;
    assert!(frozen.operations().any(|o| o.kind == OpKind::Matmul));
    for o in frozen.operations() {
        assert!(OpKind::Conv2d.leaves().contains(&o.kind));
        assert!(o.kind.schema().accepts(o.operands.len(), o.results.len()));
    }
    Ok(())
}

#[test]
fn lowering_bundle_is_atomic_across_upgrades() -> Result<()> {
    let mut registry = PrimitiveRegistry::new();
    let mut backends = BackendRegistry::default();
    let x = Tensor::full(3f64, (), &CPU)?;
    let inputs = [TensorSpec::of(&x)];
    let square = make_ir(|a| Ok(vec![a[0].square()?]), &inputs)?;
    let other = make_ir(|a| Ok(vec![a[0].powf(2.)?]), &inputs)?;
    let bad = make_ir(|a| Ok(vec![a[0].clone(), a[0].clone()]), &inputs)?;
    assert!(PrimitiveDefinition::decomposition(OpKind::Square, 1, other.clone()).is_err());
    let def = |v| PrimitiveDefinition::decomposition(OpKind::Square, v, square.clone());
    let old = registry.register_primitive(def(1)?)?;
    assert!(
        registry
            .register_with_lowerings(
                def(2)?,
                &mut backends,
                &[("interpreter", &other), ("native", &bad)]
            )
            .is_err()
    );
    assert_eq!(registry.get(&old)?.kind(), Some(OpKind::Square));
    let id =
        registry.register_with_lowerings(def(2)?, &mut backends, &[("interpreter", &other)])?;
    assert!(registry.get(&old).is_err());
    let d = registry.get(&id)?;
    assert_eq!(
        backends.lower("interpreter", d)?.fingerprint()?,
        other.freeze(false)?.fingerprint()?
    );
    assert_eq!(
        backends.lower("native", d)?.fingerprint()?,
        square.freeze(false)?.fingerprint()?
    );
    assert_eq!(d.execute(&[x])?[0].to_scalar::<f64>()?, 9.);
    Ok(())
}

#[test]
fn dialect_forms_resolve_to_the_same_static_rules_as_primitives() -> Result<()> {
    let registry = PrimitiveRegistry::new();
    for family in registry.builtins() {
        for &kind in family.kinds {
            let operation = registry.operation(kind.name(), &CPU, DType::F32, 1)?;
            let matches = operation
                .rules
                .iter()
                .filter(|row| row.kind == kind && row.rules.arity == family.arity)
                .collect::<Vec<_>>();
            assert_eq!(matches.len(), 1, "{kind:?}");
            assert!(std::ptr::eq(matches[0].rules, family), "{kind:?}");
            if let Some(op) = Primitive::from_name(kind.name()) {
                assert!(std::ptr::eq(op.rule(), family), "{kind:?}");
            }
        }
    }
    Ok(())
}
