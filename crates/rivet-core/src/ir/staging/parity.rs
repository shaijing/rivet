//! Differential checks through text serialization, a fresh context and freezing.
use super::*;
use crate::{
    Device, RandomKey, Special, Tensor,
    ir::{IndexAction, RandomDraw, make_ir},
};
fn round_trip(program: &Program) -> Result<FrozenProgram> {
    let ir = Function::parse(&program.pliron_ir(false)?).map_err(compilation)?;
    FrozenProgram::lower(&ir)
}

fn parity(program: &Program, inputs: &[Tensor]) -> Result<()> {
    let frozen = round_trip(program)?;
    assert_eq!(frozen.inputs(), program.inputs());
    assert_eq!(frozen.output_specs(), program.output_specs());
    assert_eq!(frozen.effects(), program.effects());
    let mut bad = inputs.to_vec();
    bad[0] = Tensor::ones([13], DType::F64, &Device::Cpu)?;
    assert_eq!(
        frozen.run(&bad).unwrap_err().to_string(),
        program.run(&bad).unwrap_err().to_string()
    );
    let expected = program.run(inputs)?;
    for snapshot in [frozen, program.freeze(true)?] {
        assert_eq!(snapshot.effects(), program.effects());
        let actual = snapshot.run(inputs)?;
        assert_eq!(actual.len(), expected.len());
        for (i, (a, b)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(TensorSpec::of(a), TensorSpec::of(b));
            let bits = |t: &Tensor| -> Result<Vec<_>> {
                Ok(t.to_dtype(DType::F64)?
                    .to_vec::<f64>()?
                    .into_iter()
                    .map(f64::to_bits)
                    .collect())
            };
            assert_eq!(bits(a)?, bits(b)?, "result {i}");
        }
    }
    Ok(())
}

#[test]
fn tensor_language() -> Result<()> {
    let beta = Special::betainc(2.5, 3.5)?;
    let Special::Betainc(shape) = beta else {
        unreachable!()
    };
    for (dtype, cast) in [(DType::F32, DType::F64), (DType::F64, DType::F32)] {
        let x = Tensor::from_slice(&[0.125f64, 0.25, 0.5, 0.75], [2, 2], &Device::Cpu)?
            .to_dtype(dtype)?;
        let y = Tensor::from_slice(&[0.5f64, 0.25], [2], &Device::Cpu)?.to_dtype(dtype)?;
        let program = make_ir(
            |xs| {
                let x = &xs[0];
                let y = &xs[1];
                let mut out = Vec::new();
                for op in [
                    Primitive::Add,
                    Primitive::Sub,
                    Primitive::Mul,
                    Primitive::Div,
                    Primitive::Pow,
                    Primitive::Atan2,
                    Primitive::Hypot,
                    Primitive::Minimum,
                    Primitive::Maximum,
                    Primitive::Matmul,
                    Primitive::Less,
                    Primitive::Eq,
                    Primitive::Ne,
                    Primitive::Le,
                    Primitive::Ge,
                ] {
                    out.push(x.bind(op, &[x, y])?);
                }
                for op in [
                    Primitive::Neg,
                    Primitive::Sin,
                    Primitive::Cos,
                    Primitive::Exp,
                    Primitive::Log,
                    Primitive::Tanh,
                    Primitive::Sqrt,
                    Primitive::Sigmoid,
                    Primitive::Abs,
                    Primitive::Powf(-2.5),
                    Primitive::Cast(cast),
                    Primitive::StopGradient,
                    Primitive::Permute(vec![1, 0]),
                    Primitive::Reshape(vec![4].into()),
                    Primitive::Broadcast(vec![3, 2, 2].into()),
                ] {
                    out.push(x.bind(op, &[x])?);
                }
                for axes in [vec![], vec![0], vec![1, 0]] {
                    for keep in [true, false] {
                        out.push(x.mean(&axes, keep)?);
                        out.push(x.sum(&axes, keep)?);
                    }
                }
                for kind in [
                    Special::Erf,
                    Special::Erfc,
                    Special::Erfinv,
                    Special::Gamma,
                    Special::Lgamma,
                    Special::Digamma,
                    Special::Polygamma(2),
                    Special::LogNdtr,
                    beta,
                    Special::zeta(2.5)?,
                    Special::BesselJn(3),
                    Special::BesselYn(1),
                    Special::PositiveLgamma,
                    Special::BetaDensity(shape),
                    Special::LogNdtrSlope,
                    Special::LogNdtrRemainder,
                ] {
                    out.push(x.bind(Primitive::Special(kind), &[x])?);
                }
                Ok(out)
            },
            &[TensorSpec::of(&x), TensorSpec::of(&y)],
        )?;
        parity(&program, &[x, y])?;
    }
    Ok(())
}

#[test]
fn index_actions_and_duplicate_indices() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 2., 3., 4., 5., 6.], [2, 3], &Device::Cpu)?;
    for dtype in [DType::U8, DType::U32, DType::I16, DType::I32, DType::I64] {
        let ids = Tensor::from_slice(&[1i64, 1, 0, 2], [2, 2], &Device::Cpu)?
            .to_dtype(dtype)?
            .t()?;
        let program = make_ir(
            |xs| {
                let a = &xs[0];
                let mut outputs = vec![];
                for select in [true, false] {
                    let indices = if select { ids.get(1)? } else { ids.clone() };
                    let map = IndexAction::new(x.shape(), &indices, 1, select)?;
                    let y = a.bind(Primitive::Index(map.clone()), &[a])?;
                    outputs.push(a.bind(Primitive::Index(map.transpose()), &[&y])?);
                    outputs.push(a.bind(Primitive::IndexedAdd(map.transpose()), &[a, &y])?);
                    outputs.push(y);
                }
                let placement = IndexAction::placement(x.shape(), &ids.get(0)?, 1)?;
                let selected = a.bind(Primitive::Index(placement.transpose()), &[a])?;
                outputs.push(a.bind(Primitive::Index(placement), &[&selected])?);
                Ok(outputs)
            },
            &[TensorSpec::of(&x)],
        )?;
        parity(&program, std::slice::from_ref(&x))?;
    }
    Ok(())
}

#[test]
fn draws_guards_and_errors_survive_freezing() -> Result<()> {
    let spec = TensorSpec::new([2], DType::F32, Device::Cpu)?;
    let key = RandomKey::new(u64::MAX);
    let draw = RandomDraw::normal(key, spec.clone())
        .batched(2)?
        .batched(3)?;
    let program = make_ir(
        |xs| {
            let x = &xs[0];
            let _unused = x.square()?;
            let _duplicate = x.square()?;
            let checked = x.bind(Primitive::LoopIndex, &[x])?;
            let _unused_guard = x.bind(Primitive::LoopGuard, &[&checked, x])?;
            Ok(vec![
                x.random_uniform(key)?,
                x.bind(Primitive::Random(draw), &[])?,
                x.random_uniform(key)?,
            ])
        },
        &[spec],
    )?;
    let frozen = program.freeze(true)?;
    assert_eq!(frozen.effects().len(), 5);
    for value in [1.0f32, 0.5] {
        let args = [Tensor::full(value, [2], &Device::Cpu)?];
        assert_eq!(
            program.run(&args).unwrap_err().to_string(),
            frozen.run(&args).unwrap_err().to_string()
        );
    }
    let args = [Tensor::zeros([2], DType::F32, &Device::Cpu)?];
    frozen.run(&args)?;
    parity(&program, &args)
}

#[test]
fn invalid_payloads_do_not_change_the_original_program() -> Result<()> {
    let x = Tensor::ones([2], DType::F32, &Device::Cpu)?;
    let ids = Tensor::from_slice(&[0u8, 1], [2], &Device::Cpu)?;
    let program = make_ir(
        |xs| Ok(vec![xs[0].index_select(&ids, 0)?]),
        &[TensorSpec::of(&x)],
    )?;
    let text = program.pliron_ir(false)?;
    let malformed = |bits: &str| -> Result<FrozenProgram> {
        let replaced = text.replace("rivet.bits [0, 1]", bits);
        assert_ne!(text, replaced);
        let ir = Function::parse(&replaced).map_err(compilation)?;
        FrozenProgram::lower(&ir)
    };
    assert!(
        malformed("rivet.bits [256, 1]")
            .unwrap_err()
            .to_string()
            .contains("index does not fit")
    );
    assert!(matches!(
        malformed("rivet.bits [2, 1]"),
        Err(Error::InvalidIndex { .. })
    ));
    parity(&program, &[x])
}

#[test]
fn verifier_rejects_inconsistent_operands_without_mutating_source() -> Result<()> {
    let inputs = [
        TensorSpec::new([3], DType::F32, Device::Cpu)?,
        TensorSpec::new([3], DType::F64, Device::Cpu)?,
    ];
    let program = make_ir(|args| Ok(vec![args[0].add(&args[0])?]), &inputs)?;
    let ir = program.function()?;
    let text = ir.text().replace("(v0, v0)", "(v0, v1)");
    let check = Function::parse(&text)
        .map_err(compilation)
        .and_then(|f| FrozenProgram::lower(&f));
    assert!(check.is_err());
    assert!(program.pliron_ir(false)?.contains("rivet.add"));
    Ok(())
}

#[test]
fn foreign_expression_cannot_enter_trace() -> Result<()> {
    let inputs = [TensorSpec::new([2], DType::F32, Device::Cpu)?];
    let mut foreign = None;
    make_ir(
        |xs| {
            foreign = Some(xs[0].clone());
            Ok(vec![xs[0].clone()])
        },
        &inputs,
    )?;
    let captured = foreign.expect("captured expression");
    assert!(make_ir(|xs| Ok(vec![xs[0].add(&captured)?]), &inputs).is_err());
    Ok(())
}

#[test]
fn nested_derivatives_and_state_survive_round_trip() -> Result<()> {
    let t = |x: f64| Tensor::full(x, (), &Device::Cpu);
    let spec = TensorSpec::of(&t(2.)?);
    let unary = std::slice::from_ref(&spec);
    let square = make_ir(|x| Ok(vec![x[0].square()?]), unary)?;
    let rule = make_ir(
        |x| Ok(vec![x[0].mul(&x[1])?]),
        &[spec.clone(), spec.clone()],
    )?;
    for custom in [square.custom_jvp(&rule)?, square.custom_vjp(&rule, true)?] {
        let replay = make_ir(|x| Ok(vec![x[0].checkpoint(&custom)?]), unary)?;
        let p = make_ir(
            |x| Ok(vec![x[0].switch(&[square.clone(), replay], x)?]),
            unary,
        )?;
        parity(&p, &[t(2.)?])?;
        let input = t(2.)?.require_grad()?;
        let y = round_trip(&p)?.run(std::slice::from_ref(&input))?;
        y[0].backward()?;
        assert_eq!(input.grad()?.unwrap().to_scalar::<f64>()?, 2.);
        assert_eq!(
            p.linearize_ir()?.grad(&[t(2.)?])?[0].to_scalar::<f64>()?,
            2.
        );
    }
    let tick = make_ir(
        |x| {
            let next = x[0].add(&x[1])?;
            let index = x[0].bind(Primitive::LoopIndex, &[&x[0]])?;
            Ok(vec![index, next])
        },
        &[spec.clone(), spec],
    )?;
    let frozen = round_trip(&tick)?;
    assert!(frozen.with_state(&[]).is_err());
    let mut run = frozen.with_state(&[t(3.)?])?;
    run.run(&[t(1.)?])?;
    assert!(run.run(&[t(0.5)?]).is_err());
    assert_eq!(run.state()[0].to_scalar::<f64>()?, 4.);
    Ok(())
}
