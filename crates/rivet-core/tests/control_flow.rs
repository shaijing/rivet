use rivet_core::*;
#[test]
fn counted() -> Result<()> {
    let x = Tensor::from_slice(&[2f32], (), &Device::Cpu)?;
    let y = fori_loop(0, 3, |_, x| x.add(x), &x, Default::default())?;
    assert_eq!(y.to_scalar::<f32>()?, 16.);
    Ok(())
}
fn f(x: f32) -> Result<Tensor> {
    Tensor::from_slice(&[x], (), &Device::Cpu)
}
fn int(x: i64) -> Result<Tensor> {
    Tensor::from_slice(&[x], (), &Device::Cpu)
}
#[test]
fn counted_ad() -> Result<()> {
    for checkpoint in [true, false] {
        let fun = |x: &Tensor| {
            fori_loop(
                0,
                3,
                |_, y| y.mul(x),
                x,
                LoopOptions {
                    checkpoint,
                    unroll: 2,
                    ..Default::default()
                },
            )
        };
        let x = f(2.)?;
        assert_eq!(jvp(fun, &x, &f(1.)?)?.1.to_scalar::<f32>()?, 32.);
        assert_eq!(grad(fun, &x)?.to_scalar::<f32>()?, 32.);
        let (_, t) = jet(fun, &x, &[f(1.)?, f(0.)?])?;
        assert_eq!(t[1].to_scalar::<f32>()?, 48.);
        let g = make_ir(|v| grad(fun, &v[0]), &[x.spec().clone()])?;
        assert!(g.stablehlo_ir()?.contains("stablehlo.while"));
    }
    Ok(())
}
#[test]
fn dynamic_ad() -> Result<()> {
    let fun = |x: &Tensor| while_loop(|y| y.lt(&f(9.)?), |y| y.add(y), x, Some(5));
    assert_eq!(fun(&f(2.)?)?.to_scalar::<f32>()?, 16.);
    assert_eq!(grad(fun, &f(2.)?)?.to_scalar::<f32>()?, 8.);
    assert_eq!(jvp(fun, &f(2.)?, &f(1.)?)?.1.to_scalar::<f32>()?, 8.);
    assert!(fun(&f(0.)?).unwrap_err().to_string().contains("max_steps"));
    let x = Tensor::from_slice(&[1f32, 2., 4., 10.], 4, &Device::Cpu)?;
    assert_eq!(vmap(fun, &x)?.to_vec::<f32>()?, [16., 16., 16., 10.]);
    Ok(())
}
#[test]
fn scanned_ad() -> Result<()> {
    let x = Tensor::from_slice(&[1f32, 2., 3.], 3, &Device::Cpu)?;
    let fun = |x: &Tensor| {
        scan(
            |s, v| {
                let y = s.add(v)?;
                Ok((y.clone(), y))
            },
            &f(0.)?,
            x,
            ScanOptions::default(),
        )
        .and_then(|(_, ys)| ys.sum_all())
    };
    assert_eq!(fun(&x)?.to_scalar::<f32>()?, 10.);
    assert_eq!(grad(fun, &x)?.to_vec::<f32>()?, [3., 2., 1.]);
    Ok(())
}
#[test]
fn branches() -> Result<()> {
    let fun = |x: &Tensor| cond(&x.lt(&f(0.)?)?, || x.add(x), || x.square());
    for (x, y) in [(-1., 2.), (3., 6.)] {
        assert_eq!(grad(fun, &f(x)?)?.to_scalar::<f32>()?, y);
    }
    let check = |x: &Tensor| cond(&x.lt(&int(1)?)?, || x.add(x), || x.div(&int(0)?));
    assert_eq!(check(&int(0)?)?.to_scalar::<i64>()?, 0);
    assert!(check(&int(2)?).is_err());
    Ok(())
}
#[test]
fn mapped_grad_cond() -> Result<()> {
    let x = Tensor::from_slice(&[2f32, 3.], 2, &Device::Cpu)?;
    let y = f(3.)?;
    let fun = |c: &Tensor| cond(&c.lt(&y)?, || c.mul(c), || c.add(c));
    let g = |x: &Tensor| vmap(|c| grad(fun, c), x);
    let ir = make_ir(|xs| g(&xs[0]), &[x.spec().clone()])?;
    ir.stablehlo_ir()?;
    assert_eq!(g(&x)?.to_vec::<f32>()?, [4., 2.]);
    Ok(())
}
#[test]
fn scan_history_is_linear() -> Result<()> {
    let x = Tensor::zeros([32], DType::F32, &Device::Cpu)?;
    let fun = |x: &Tensor| {
        scan(
            |s, v| {
                let y = s.add(v)?;
                Ok((y.clone(), y))
            },
            &f(0.)?,
            x,
            ScanOptions::default(),
        )
        .and_then(|(_, ys)| ys.sum_all())
    };
    let hlo = make_ir(|xs| grad(fun, &xs[0]), &[x.spec().clone()])?.stablehlo_ir()?;
    assert!(hlo.contains("stablehlo.dynamic_update_slice"));
    assert!(!hlo.contains("32x32xf32"));
    Ok(())
}
#[test]
fn mapped_while_has_one_loop() -> Result<()> {
    let x = Tensor::from_slice(&[1f32, 2., 4., 10.], 4, &Device::Cpu)?;
    let fun = |x: &Tensor| while_loop(|y| y.lt(&f(9.)?), |y| y.add(y), x, Some(5));
    let hlo = make_ir(|xs| vmap(fun, &xs[0]), &[x.spec().clone()])?.stablehlo_ir()?;
    assert_eq!(hlo.matches("stablehlo.while").count(), 1);
    Ok(())
}
#[test]
fn reject_changed_nested_carry() -> Result<()> {
    let init = vec![vec![f(1.)?], vec![f(2.)?]];
    let bad = fori_loop(
        0,
        1,
        |_, _| Ok(vec![vec![f(1.)?, f(2.)?], vec![]]),
        &init,
        LoopOptions::default(),
    );
    assert!(bad.unwrap_err().to_string().contains("structure"));
    Ok(())
}
#[test]
fn mapped_scan_has_one_loop() -> Result<()> {
    let x = Tensor::from_slice(&[1f32, 2., 4., 10.], (2, 2), &Device::Cpu)?;
    let fun = |x: &Tensor| {
        scan(
            |s, v| {
                let y = s.add(v)?;
                Ok((y.clone(), y))
            },
            &f(0.)?,
            x,
            ScanOptions::default(),
        )
        .map(|(_, ys)| ys)
    };
    let hlo = make_ir(|xs| vmap(fun, &xs[0]), &[x.spec().clone()])?.stablehlo_ir()?;
    assert_eq!(hlo.matches("stablehlo.while").count(), 1);
    assert_eq!(
        vmap(fun, &x)?.flatten_all()?.to_vec::<f32>()?,
        [1., 3., 4., 14.]
    );
    Ok(())
}

#[test]
fn bounded_reverse_over_reverse() -> Result<()> {
    for checkpoint in [false, true] {
        let fun = |x: &Tensor| {
            while_loop(
                |y| y.lt(&f(3.)?),
                |y| y.mul(y),
                x,
                WhileOptions {
                    max_steps: Some(2),
                    checkpoint,
                },
            )
        };
        assert_eq!(grad(|v| grad(fun, v), &f(2.)?)?.to_scalar::<f32>()?, 2.);
        assert_eq!(grad(|v| grad(fun, v), &f(1.5)?)?.to_scalar::<f32>()?, 27.);
    }
    Ok(())
}

#[test]
fn nested_regions_are_typed_and_replayable() -> Result<()> {
    let p = make_ir(
        |xs| {
            while_loop(
                |x| x.lt(&xs[1]),
                |x| cond(&x.lt(&xs[2])?, || x.add(&xs[3]), || x.add(&xs[3])),
                &xs[0],
                Some(8),
            )
        },
        &vec![int(0)?.spec().clone(); 4],
    )?;
    let text = p.pliron_ir();
    for name in ["rivet.while_loop", "rivet.cond", "rivet.lt", "rivet.add"] {
        assert!(text.contains(name), "{text}");
    }
    let children = p.regions()?;
    assert_eq!(
        children[0].primitive,
        RegionPrimitive::While { max_steps: Some(8) }
    );
    assert_eq!(
        children[0].captures,
        [RegionCapture {
            input: 1,
            parent_slot: 1
        }]
    );
    assert_eq!(children[1].role, RegionRole::Body);
    let nested = children[1].program.regions();
    assert_eq!(nested[0].role, RegionRole::TrueBranch);
    assert_eq!(nested[0].signature.inputs.len(), 2);
    assert_eq!(
        nested[0].program.eval(&[int(2)?, int(5)?])?[0].to_scalar::<i64>()?,
        7
    );
    let plan = p.freeze()?;
    drop(p);
    for (limit, delta, expected) in [(5, 2, 6), (7, 3, 9)] {
        assert_eq!(
            plan.eval(&[int(0)?, int(limit)?, int(3)?, int(delta)?])?[0].to_scalar::<i64>()?,
            expected
        );
    }
    Ok(())
}
