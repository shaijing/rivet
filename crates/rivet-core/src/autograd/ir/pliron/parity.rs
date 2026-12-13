//! Differential checks through text serialization, a fresh context and freezing.
use super::*;
use crate::{
    Device, RandomKey, Special, Tensor,
    autograd::{IndexAction, RandomDraw, make_ir},
};
use ::pliron::{irfmt::parsers::spaced, parsable::parse_from_str};

fn round_trip(program: &Program) -> Result<FrozenProgram> {
    let text = program.pliron_ir(false)?;
    let mut ctx = Context::new();
    let root = parse_from_str(spaced(Operation::top_level_parser()), &mut ctx, &text)
        .unwrap_or_else(|error| panic!("{text}: {}", error.disp(&ctx)));
    Function { ctx, root }.verify()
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
                    Primitive::Matmul,
                    Primitive::Less,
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
    use ::pliron::linked_list::ContainsLinkedList;
    let x = Tensor::ones([2], DType::F32, &Device::Cpu)?;
    let ids = Tensor::from_slice(&[0u8, 1], [2], &Device::Cpu)?;
    let program = make_ir(
        |xs| Ok(vec![xs[0].index_select(&ids, 0)?]),
        &[TensorSpec::of(&x)],
    )?;
    let ir = Function::import(&program)?;
    let func = Operation::get_op::<FuncOp>(ir.root, &ir.ctx).unwrap();
    let entry = func.get_entry_block(&ir.ctx);
    let op = entry.deref(&ir.ctx).iter(&ir.ctx).next().unwrap();
    // A narrowing cast would incorrectly turn 256 into a valid U8 index.
    op.deref_mut(&ir.ctx)
        .attributes
        .set(ident!("bits"), Bits(vec![256, 1]));
    assert!(
        ir.verify()
            .unwrap_err()
            .to_string()
            .contains("index does not fit")
    );
    op.deref_mut(&ir.ctx)
        .attributes
        .set(ident!("bits"), Bits(vec![2, 1]));
    assert!(matches!(ir.verify(), Err(Error::InvalidIndex { .. })));
    parity(&program, &[x])
}
