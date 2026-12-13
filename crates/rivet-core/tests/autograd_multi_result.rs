use rivet_core::{
    Device, Result, Tensor,
    autograd::{FrozenBuilder, Producer, TensorSpec, make_ir, scan},
};

fn t(v: f64) -> Result<Tensor> {
    Tensor::full(v, (), &Device::Cpu)
}

#[test]
fn scan_owns_both_results_even_when_one_slot_is_dead() -> Result<()> {
    let args = [t(1.)?, Tensor::from_slice(&[2., 3.], 2, &Device::Cpu)?];
    let p = make_ir(
        |a| {
            let (c, ys) = scan(|c, x| Ok((c.add(x)?, c.mul(x)?)), &a[0], &a[1])?;
            Ok(vec![ys.clone(), c, ys])
        },
        &args.each_ref().map(TensorSpec::of),
    )?;
    assert_eq!(p.operations().len(), 1);
    for cse in [false, true] {
        let f = p.freeze(cse)?;
        assert_eq!(f.instruction_count(), 1);
        assert_eq!(f.operations().next().expect("scan").results, [2, 3]);
        assert_eq!(f.outputs(), [3, 2, 3]);
        assert_eq!(
            f.values()[3].producer,
            Producer::Operation {
                operation: 0,
                result: 1
            }
        );
        let y = f.run(&args)?;
        assert_eq!(y[0].to_vec::<f64>()?, [2., 9.]);
        assert_eq!(y[1].to_scalar::<f64>()?, 6.);
        assert_eq!(y[0].id(), y[2].id());
    }
    Ok(())
}

#[test]
fn calls_keep_result_order_effects_and_stable_value_ids() -> Result<()> {
    let spec = [TensorSpec::of(&t(0.)?)];
    let cond = make_ir(|a| Ok(vec![a[0].lt_scalar(1.)?]), &spec)?;
    let guard = make_ir(
        |a| {
            Ok(vec![a[0].while_loop(
                &cond,
                &make_ir(|a| Ok(a.to_vec()), &spec)?,
                0,
            )?])
        },
        &spec,
    )?
    .freeze(false)?;
    let triple = make_ir(
        |a| Ok(vec![a[0].square()?, a[0].neg()?, a[0].clone()]),
        &spec,
    )?
    .freeze(false)?;
    let mut b = FrozenBuilder::new(&spec)?;
    assert!(b.call(&triple, &[1], None).is_err());
    assert!(b.call(&triple, &[0], Some(&[3])).is_err());
    assert!(b.call(&guard, &[0], Some(&[]))?.is_empty());
    let empty = b.finish(&[])?;
    assert!(empty.run(&[t(0.)?]).is_err());
    assert!(empty.run(&[t(1.)?])?.is_empty());
    assert_eq!(b.call(&triple, &[0], None)?, [1, 2, 3]);
    assert_eq!(b.call(&triple, &[1], Some(&[1, 0]))?, [4, 5]);
    let p = b.finish(&[4, 5, 5])?;
    assert_eq!(p.instruction_count(), 3);
    assert_eq!(p.values().len(), 6);
    assert_eq!(p.values()[0].producer, Producer::Argument(0));
    assert_eq!(
        p.values()[5].producer,
        Producer::Operation {
            operation: 2,
            result: 1
        }
    );
    assert_eq!(p.effects()[0].path, [0, 0, 0]);
    let y = p.run(&[t(2.)?])?;
    assert_eq!(y[0].to_scalar::<f64>()?, -4.);
    assert_eq!(y[1].to_scalar::<f64>()?, 16.);
    assert_eq!(y[1].id(), y[2].id());
    assert!(p.run(&[t(0.)?]).is_err());
    assert_eq!(
        p.as_program()?
            .vjp()?
            .run(&[t(2.)?, t(1.)?, t(1.)?, t(1.)?])?[0]
            .to_scalar::<f64>()?,
        60.
    );
    assert_eq!(empty.instruction_count(), 1);
    Ok(())
}
