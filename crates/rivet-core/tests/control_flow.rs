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
        // A single grouped iteration plus a remainder has no back edge.
        assert!(!g.stablehlo_ir()?.contains("stablehlo.while"));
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

#[test]
fn linear_loop_needs_no_tape_or_recomputation() -> Result<()> {
    let x = f(1.)?;
    for checkpoint in [false, true] {
        let fun = |v: &Tensor| {
            fori_loop(
                0,
                17,
                |_, x| x.add(x),
                v,
                LoopOptions {
                    checkpoint,
                    ..Default::default()
                },
            )
        };
        let program = make_ir(|v| grad(fun, &v[0]), &[x.spec().clone()])?;
        let hlo = program.stablehlo_ir()?;
        assert!(!hlo.contains("17xf32"));
        assert!(!hlo.contains("17xi64"));
        assert_eq!(hlo.matches("stablehlo.while").count(), 2);
        assert_eq!(grad(fun, &x)?.to_scalar::<f32>()?, 131072.);
    }
    Ok(())
}

#[test]
fn mixed_carry_coefficients_and_captured_gradient() -> Result<()> {
    let x = f(2.)?;
    let fun = |x: &Tensor| {
        let init = (int(0)?, x.clone(), int(3)?, f(1.)?);
        let out = while_loop(
            |s| s.0.lt(&s.2),
            |s| Ok((s.0.add(&int(1)?)?, s.1.mul(x)?, s.2.clone(), s.3.add(&s.1)?)),
            &init,
            Some(4),
        )?;
        out.1.add(&out.3)
    };
    // x^4 + x^3 + x^2 + x + 1
    assert_eq!(grad(fun, &x)?.to_scalar::<f32>()?, 49.);
    assert_eq!(jvp(fun, &x, &f(1.)?)?.1.to_scalar::<f32>()?, 49.);
    let (_, series) = jet(fun, &x, &[f(1.)?, f(0.)?])?;
    assert_eq!(series[1].to_scalar::<f32>()?, 62.);
    let program = make_ir(
        |v| jvp(fun, &v[0], &v[1]),
        &[x.spec().clone(), x.spec().clone()],
    )?;
    // Four primals, two floating tangents, then captures.
    let body = &program.regions()?[1];
    assert_eq!(body.signature.outputs.len(), 6);
    Ok(())
}

#[test]
fn inactive_lanes_do_not_poison_reverse_mode() -> Result<()> {
    let x = Tensor::from_slice(&[-1f32, 1.], 2, &Device::Cpu)?;
    let branch = |t: &Tensor| cond(&t.gt(&f(0.)?)?, || t.sqrt(), || t.neg()?.sqrt());
    let g = grad(|v| vmap(branch, v)?.sum_all(), &x)?;
    assert_eq!(g.to_vec::<f32>()?, [-0.5, 0.5]);
    let body = |t: &Tensor| while_loop(|v| v.gt(&f(0.)?), |v| v.sqrt()?.neg(), t, Some(1));
    let g = grad(|v| vmap(body, v)?.sum_all(), &x)?;
    assert_eq!(g.to_vec::<f32>()?, [1., -0.5]);
    Ok(())
}

#[test]
fn unbounded_reverse_matches_taped_across_binary_boundaries() -> Result<()> {
    let x = f(1.01)?;
    for n in [0, 1, 2, 3, 7, 8, 9, 17, 32, 33, 129] {
        let end = int(n)?;
        let run = |x: &Tensor, bound| {
            while_loop(
                |s| s.0.lt(&end),
                |s| Ok((s.0.add(&int(1)?)?, s.1.mul(x)?)),
                &(int(0)?, x.clone()),
                bound,
            )
            .map(|s| s.1)
        };
        let g = grad(|v| run(v, None), &x)?.to_scalar::<f32>()?;
        let reference = grad(|v| run(v, Some(129)), &x)?.to_scalar::<f32>()?;
        assert_eq!(g, reference, "trip count {n}");
        let expected = (n + 1) as f32 * 1.01f32.powi(n as i32);
        assert!(
            (g - expected).abs() <= expected * 1.0e-5,
            "{n} {g} {expected}"
        );
    }
    Ok(())
}

#[test]
fn unbounded_reverse_over_reverse() -> Result<()> {
    let fun = |x: &Tensor| while_loop(|y| y.lt(&f(3.)?), |y| y.mul(y), x, None);
    assert_eq!(grad(|v| grad(fun, v), &f(1.5)?)?.to_scalar::<f32>()?, 27.);
    Ok(())
}

#[test]
fn nested_linear_captures_are_not_taped() -> Result<()> {
    let fun = |x: &Tensor| {
        fori_loop(
            0,
            13,
            |i, c| {
                cond(
                    &i.lt(&int(5)?)?,
                    || c.add(c),
                    || fori_loop(0, 2, |_, y| y.add(y), c, LoopOptions::default()),
                )
            },
            x,
            LoopOptions::default(),
        )
    };
    let x = Tensor::ones([11], DType::F32, &Device::Cpu)?;
    let g = |x: &Tensor| grad(|v| fun(v)?.sum_all(), x);
    let hlo = make_ir(|v| g(&v[0]), &[x.spec().clone()])?.stablehlo_ir()?;
    assert!(!hlo.contains("13x11xf32"));
    assert_eq!(g(&x)?.to_vec::<f32>()?, vec![2097152.; 11]);
    Ok(())
}

#[test]
fn checkpoint_stack_is_logarithmic() -> Result<()> {
    let x = f(1.)?;
    let g = |x: &Tensor| {
        grad(
            |v| {
                fori_loop(
                    0,
                    1024,
                    |_, y| y.mul(y),
                    v,
                    LoopOptions {
                        checkpoint: true,
                        ..Default::default()
                    },
                )
            },
            x,
        )
    };
    let hlo = make_ir(|v| g(&v[0]), &[x.spec().clone()])?.stablehlo_ir()?;
    assert!(hlo.contains("11xf32"));
    assert!(!hlo.contains("1024xf32"));
    Ok(())
}
