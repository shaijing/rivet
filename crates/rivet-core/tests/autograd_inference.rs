//! Compare the two public inference paths without executing tensor kernels.
use rivet_core::{
    DType, Device, Error, RandomKey, Result, Tensor,
    ir::{
        IndexAction, MatrixFunction, Primitive, PrimitiveRegistry, RandomDraw, TensorSpec, make_ir,
    },
};
use std::collections::HashSet;

const CPU: Device = Device::Cpu;

fn compare(op: &Primitive, inputs: &[&TensorSpec]) -> bool {
    let types = inputs.iter().map(|s| s.value_type()).collect::<Vec<_>>();
    match (op.abstract_eval(&types), op.infer(inputs)) {
        (Ok(eval), Ok(spec)) => {
            let bindings = Default::default();
            for guard in eval.constraints {
                guard
                    .check(&bindings)
                    .unwrap_or_else(|e| panic!("{op:?} {types:?}: {e}"));
            }
            let actual = TensorSpec::from_abstract(&eval.value, &bindings, CPU).unwrap();
            assert_eq!(actual, spec, "{op:?} {types:?}");
            true
        }
        (Err(_), Err(_)) => false,
        (a, b) => panic!("{op:?} {types:?}: abstract {a:?}, concrete {b:?}"),
    }
}

#[test]
fn every_builtin_has_a_valid_signature() -> Result<()> {
    use Primitive::*;
    let registry = PrimitiveRegistry::new();
    let s = TensorSpec::new((), DType::F64, CPU)?;
    let mut covered = HashSet::new();
    let mut valid = |op: &Primitive, args: &[&TensorSpec]| {
        assert!(compare(op, args), "{op:?} {args:?}");
        let mut extra = args.to_vec();
        extra.push(&s);
        assert!(!compare(op, &extra));
        covered.insert((op.kind(), op.rule().arity));
    };
    let m = TensorSpec::new([2, 2], DType::F64, CPU)?;
    for row in registry.capability_matrix() {
        if let Some(op) = Primitive::from_name(row.name) {
            valid(&op, &vec![&m; op.arity()]);
            for dtype in [DType::F32, DType::I64, DType::U8] {
                let x = TensorSpec::new([2, 2], dtype, CPU)?;
                compare(&op, &vec![&x; op.arity()]);
            }
        }
    }
    use rivet_core::Special as S;
    let beta = S::betainc(2., 3.)?;
    let S::Betainc(shape) = beta else {
        unreachable!()
    };
    for f in [
        beta,
        S::BetaDensity(shape),
        S::zeta(2.)?,
        S::Polygamma(1),
        S::BesselJn(2),
        S::BesselYn(2),
    ] {
        valid(&Special(f), &[&m]);
    }
    let key = RandomKey::new(1);
    for op in [
        Constant(Tensor::ones([2, 2], DType::F64, &CPU)?),
        Scalar(2., DType::I64),
        Random(RandomDraw::uniform(key, m.clone())),
        Random(RandomDraw::normal(key, m.clone())),
        DeviceCopy(CPU),
        Powf(2.),
        Cast(DType::F32),
        Min(vec![0], true),
        Max(vec![1], false),
        Sum(vec![0, 1], false),
        Mean(vec![1], true),
        Reshape([4].into()),
        Broadcast([3, 2, 2].into()),
        Permute(vec![1, 0]),
        Factor(MatrixFunction::Inverse),
        FactorJvp(MatrixFunction::Inverse),
        FactorVjp(MatrixFunction::Inverse),
    ] {
        valid(&op, &vec![&m; op.arity()]);
    }
    for gather in [false, true] {
        let ids = Tensor::from_slice(&[1i64, 0], 2, &CPU)?;
        let ids = if gather { ids.reshape([2, 1])? } else { ids };
        let read = IndexAction::new(&m.shape, &ids, 1, !gather)?;
        let selected = Index(read.clone()).infer(&[&m])?;
        valid(&Index(read.clone()), &[&m]);
        valid(&Index(read.transpose()), &[&selected]);
        valid(&IndexedAdd(read.transpose()), &[&m, &selected]);
    }

    // Construct region primitives through their public tracing APIs.
    let body = make_ir(|x| Ok(vec![x[0].square()?]), std::slice::from_ref(&s))?;
    let rule = make_ir(|x| Ok(vec![x[0].mul(&x[1])?]), &[s.clone(), s.clone()])?;
    let regions = make_ir(
        |x| {
            Ok(vec![
                x[0].checkpoint(&body)?,
                x[0].cond(&body, &body, x)?,
                x[0].switch(&[body.clone(), body.clone()], x)?,
                x[0].fori_loop(0, 2, |_, c| c.square())?,
                x[0].while_loop(&body, &body, 2)?,
            ])
        },
        std::slice::from_ref(&s),
    )?;
    let scan = make_ir(
        |x| {
            let (carry, values) =
                rivet_core::autograd::scan(|c, t| Ok((c.add(t)?, c.mul(t)?)), &x[0], &x[1])?;
            Ok(vec![carry, values])
        },
        &[s.clone(), TensorSpec::new([3], DType::F64, CPU)?],
    )?;
    for p in [
        regions,
        scan,
        body.custom_vjp(&rule, false)?.grad()?,
        body.custom_jvp(&rule)?,
        body.custom_vjp(&rule, true)?,
    ] {
        let mut specs = p.inputs().iter().collect::<Vec<_>>();
        for step in p.instructions() {
            let args = step.args.iter().map(|&i| specs[i]).collect::<Vec<_>>();
            valid(&step.op, &args);
            specs.push(&step.spec);
        }
    }
    let missing = registry
        .capability_matrix()
        .into_iter()
        .filter(|r| !covered.contains(&(r.kind, r.rules.arity)))
        .map(|r| r.name)
        .collect::<Vec<_>>();
    assert!(
        missing.is_empty(),
        "missing primitive fixtures: {missing:?}"
    );
    Ok(())
}

#[test]
fn shape_and_dtype_contracts() -> Result<()> {
    use Primitive::*;
    let m = TensorSpec::new([2, 3], DType::F64, CPU)?;
    let v = TensorSpec::new([3], DType::F64, CPU)?;
    let b = TensorSpec::new([4, 1, 3, 2], DType::F64, CPU)?;
    let scalar = TensorSpec::new((), DType::F64, CPU)?;
    let empty = TensorSpec::new([0, 3], DType::F64, CPU)?;
    let other = TensorSpec::new([2, 3], DType::F32, CPU)?;
    for op in [Sum, Mean, Min, Max] {
        assert!(!compare(&op(vec![0, 0], false), &[&m]));
        assert!(!compare(&op(vec![2], true), &[&m]));
        assert!(compare(&op(vec![], false), &[&scalar]));
        compare(&op(vec![0], false), &[&empty]);
    }
    for op in [
        Reshape([5].into()),
        Broadcast([2, 1].into()),
        Permute(vec![1, 1]),
        Permute(vec![0]),
    ] {
        assert!(!compare(&op, &[&m]));
    }
    assert!(!compare(&Scalar(1.5, DType::I64), &[]));
    assert!(compare(&Matmul, &[&m, &b]));
    assert!(compare(&Matmul, &[&v, &v]));
    assert!(compare(&Matmul, &[&m, &v]));
    assert!(!compare(&Matmul, &[&scalar, &m]));
    assert!(!compare(&Matmul, &[&m, &m]));
    for row in PrimitiveRegistry::new().capability_matrix() {
        if let Some(op) = Primitive::from_name(row.name)
            && op.arity() == 2
            && !matches!(op, Matmul | LoopGuard)
        {
            assert!(compare(&op, &[&m, &v]));
            assert!(!compare(&op, &[&m, &b]));
            assert!(!compare(&op, &[&m, &other]));
        }
    }
    assert!(compare(&WhereCond, &[&scalar, &m, &v]));
    assert!(!compare(&WhereCond, &[&scalar, &m, &b]));
    Ok(())
}

#[test]
fn storage_extent_is_a_concrete_limit() {
    let huge = TensorSpec {
        shape: [usize::MAX].into(),
        dtype: DType::F64,
        device: CPU,
    };
    assert!(Primitive::Neg.abstract_eval(&[huge.value_type()]).is_ok());
    assert!(matches!(
        Primitive::Neg.infer(&[&huge]),
        Err(Error::ShapeElementCountOverflow)
    ));
}

#[cfg(feature = "nvidia-cuda")]
#[test]
fn device_mismatch_is_a_concrete_limit() -> Result<()> {
    let cpu = TensorSpec::new([2], DType::F64, CPU)?;
    let gpu = TensorSpec::new([2], DType::F64, Device::cuda(0)?)?;
    assert_eq!(cpu.value_type(), gpu.value_type());
    Primitive::Add.abstract_eval(&[cpu.value_type(), gpu.value_type()])?;
    assert!(matches!(
        Primitive::Add.infer(&[&cpu, &gpu]),
        Err(Error::DeviceMismatch)
    ));
    Ok(())
}
