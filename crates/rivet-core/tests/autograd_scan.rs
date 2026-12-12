#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Result, Tensor,
    autograd::{
        ScanOptions, TensorSpec, fori_loop, grad, linearize_many, make_ir, scan, scan_with,
    },
};

const CPU: Device = Device::Cpu;
fn scalar(n: f64) -> Result<Tensor> {
    Tensor::full(n, (), &CPU)
}
fn vector(x: &[f64]) -> Result<Tensor> {
    Tensor::from_slice(x, x.len(), &CPU)
}

#[test]
fn odd_length_outputs_restore_input_order_and_keep_every_carry_edge() -> Result<()> {
    let args = [scalar(1.)?, vector(&[1., 2., 3., 4., 5.])?];
    for reverse in [false, true] {
        let options = ScanOptions {
            reverse,
            length: Some(5),
            ..Default::default()
        };
        let p = make_ir(
            |a| {
                let (carry, ys) = scan_with(
                    |c, x| {
                        let next = c.add(x)?;
                        Ok((next.clone(), next))
                    },
                    &a[0],
                    &a[1],
                    options.clone(),
                )?;
                Ok(vec![carry, ys])
            },
            &args.each_ref().map(TensorSpec::of),
        )?;
        let (staged, map) = p.linearize()?.run(&args)?;
        let (eager, push) = linearize_many(
            |a| {
                let (carry, ys) = scan_with(
                    |c, x| {
                        let next = c.add(x)?;
                        Ok((next.clone(), next))
                    },
                    &a[0],
                    &a[1],
                    options,
                )?;
                Ok(vec![carry, ys])
            },
            &args,
        )?;
        let expected = if reverse {
            [16., 15., 13., 10., 6.]
        } else {
            [2., 4., 7., 11., 16.]
        };
        for values in [staged, eager] {
            assert_eq!(values[0].to_scalar::<f64>()?, 16.);
            assert_eq!(values[1].to_vec::<f64>()?, expected);
        }
        for linear in [push.verified()?, map, p.verify_linear()?] {
            let seeds = [scalar(2.)?, vector(&[1.; 5])?];
            assert_eq!(linear.apply(&args)?[1].to_vec::<f64>()?, expected);
            let cotangents = linear.transpose()?.apply(&seeds)?;
            assert_eq!(cotangents[0].to_scalar::<f64>()?, 7.);
            assert_eq!(
                cotangents[1].to_vec::<f64>()?,
                if reverse {
                    [3., 4., 5., 6., 7.]
                } else {
                    [7., 6., 5., 4., 3.]
                }
            );
        }
    }
    Ok(())
}

#[test]
fn scan_cubic_prefixes_support_higher_derivatives_and_batches() -> Result<()> {
    let xs = vector(&[1., -2., 3., 1., 0.])?;
    let init = scalar(2.)?;
    let objective = |a: &Tensor| {
        let (_, ys) = scan(
            |c, x| {
                let z = c.add(x)?;
                Ok((z.clone(), z.square()?.mul(&z)?))
            },
            a,
            &xs,
        )?;
        ys.sum_all()
    };
    assert_eq!(grad(grad(grad(objective)))(&init)?.to_scalar::<f64>()?, 30.);
    let mut p = make_ir(
        |a| {
            let sequence = a[0].constant(&xs)?;
            let (_, ys) = scan(
                |c, x| {
                    let z = c.add(x)?;
                    Ok((z.clone(), z.square()?.mul(&z)?))
                },
                &a[0],
                &sequence,
            )?;
            Ok(vec![ys.sum_all()?])
        },
        &[TensorSpec::of(&init)],
    )?;
    for (order, expected) in [342., 228., 108., 30.].into_iter().enumerate() {
        if order > 0 {
            p = p.grad()?;
        }
        assert_eq!(
            p.run(std::slice::from_ref(&init))?[0].to_scalar::<f64>()?,
            expected
        );
        #[cfg(target_os = "linux")]
        assert_eq!(
            p.compile()?.run(std::slice::from_ref(&init))?[0].to_scalar::<f64>()?,
            expected
        );
    }
    for n in [0, 3] {
        let mapped = p.vmap(n, &[Some(0)], &[Some(0)])?;
        assert_eq!(
            mapped.run(&[Tensor::full(2f64, n, &CPU)?])?[0].to_vec::<f64>()?,
            vec![30.; n]
        );
    }
    Ok(())
}

#[test]
fn empty_scan_and_nonpositive_trip_count_do_not_run_the_body() -> Result<()> {
    let args = [scalar(2.)?, Tensor::zeros([0, 4], DType::F64, &CPU)?];
    let options = ScanOptions {
        output_spec: Some(TensorSpec::new([2, 3], DType::F32, CPU)?),
        ..Default::default()
    };
    let (c, y) = scan_with(
        |_, _| panic!("empty scan"),
        &args[0],
        &args[1],
        options.clone(),
    )?;
    assert_eq!(c.id(), args[0].id());
    assert_eq!(y.dims(), [0, 2, 3]);
    assert_eq!(y.dtype(), DType::F32);
    let p = make_ir(
        |a| {
            let (c, y) = scan_with(|_, _| panic!("empty scan"), &a[0], &a[1], options)?;
            Ok(vec![fori_loop(1, -1, |_, _| panic!("empty loop"), &c)?, y])
        },
        &args.each_ref().map(TensorSpec::of),
    )?;
    let (out, linear) = p.linearize()?.run(&args)?;
    assert_eq!(out[1].dims(), [0, 2, 3]);
    assert_eq!(out[1].dtype(), DType::F32);
    let g = linear.transpose()?.apply(&out)?;
    assert_eq!(g[0].to_scalar::<f64>()?, 2.);
    assert_eq!(g[1].dims(), [0, 4]);
    Ok(())
}

#[test]
fn loop_indices_are_static_and_invalid_signatures_fail_early() -> Result<()> {
    let init = scalar(2.)?;
    let xs = vector(&[1., 2., 3.])?;
    let p = make_ir(
        |a| {
            Ok(vec![fori_loop(
                -1,
                3,
                |i, c| c.add(&c.scalar(i as f64)?)?.square(),
                &a[0],
            )?])
        },
        &[TensorSpec::of(&init)],
    )?;
    let y = fori_loop(-1, 3, |i, c| c.add_scalar(i as f64)?.square(), &init)?;
    assert_eq!(
        p.run(std::slice::from_ref(&init))?[0].to_scalar::<f64>()?,
        y.to_scalar::<f64>()?
    );
    assert!(fori_loop(0, 1, |_, _| Ok(xs.clone()), &init).is_err());
    assert!(scan(|_, _| Ok((xs.clone(), init.clone())), &init, &xs).is_err());
    let mut steps = 0;
    assert!(
        scan(
            |c, x| {
                steps += 1;
                Ok((c.clone(), if steps == 1 { x.clone() } else { xs.clone() }))
            },
            &init,
            &xs
        )
        .is_err()
    );
    assert_eq!(steps, 2);
    assert!(
        scan_with(
            |_, _| panic!("wrong length"),
            &init,
            &xs,
            ScanOptions {
                length: Some(2),
                ..Default::default()
            }
        )
        .is_err()
    );

    assert!(scan(|_, _| panic!("no leading axis"), &init, &init).is_err());
    Ok(())
}
