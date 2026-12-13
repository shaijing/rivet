use rivet_core::{
    DType, Device, RandomKey, Result, Tensor,
    autograd::{TensorSpec, VmapRandomness, make_ir},
};
const CPU: Device = Device::Cpu;
fn t(v: f64) -> Result<Tensor> {
    Tensor::full(v, (), &CPU)
}

#[test]
fn runtime_counts_share_one_program_and_keep_the_budget_check() -> Result<()> {
    let pair = [TensorSpec::of(&t(0.)?), TensorSpec::of(&t(0.)?)];
    let body = make_ir(|x| Ok(vec![x[1].add(&x[1])?.add(&x[0])?]), &pair)?;
    let p = make_ir(
        |x| {
            Ok(vec![x[0].dynamic_fori_loop(
                &x[0].scalar(0.)?,
                &x[1],
                &body,
                3,
            )?])
        },
        &pair,
    )?
    .optimized()?;
    assert!(p.effects().iter().any(|s| s.op == "loop_guard"));
    let grad = p.grad()?;
    let linear = p.linearize()?;
    for n in [0., 1., 2., 3.] {
        let xs = [t(1.)?, t(n)?];
        let expected = 2f64.powf(n);
        let (y, map) = linear.run(&xs)?;
        assert_eq!(y[0].to_scalar::<f64>()?, [1., 2., 5., 12.][n as usize]);
        let dx = grad.run(&xs)?;
        assert_eq!(dx[0].to_scalar::<f64>()?, expected);
        assert_eq!(dx[1].to_scalar::<f64>()?, 0.);
        assert_eq!(
            map.apply(&[t(1.)?, t(11.)?])?[0].to_scalar::<f64>()?,
            expected
        );
    }
    for bad in [4., 0.5, f64::INFINITY] {
        assert!(grad.run(&[t(1.)?, t(bad)?]).is_err());
    }
    Ok(())
}

#[test]
fn mixed_lane_termination_and_nested_stream_metadata() -> Result<()> {
    let spec = [TensorSpec::of(&t(0.)?)];
    let condition = make_ir(|x| Ok(vec![x[0].lt_scalar(8.)?]), &spec)?;
    let body = make_ir(|x| Ok(vec![x[0].add(&x[0])?]), &spec)?;
    let p = make_ir(|x| Ok(vec![x[0].while_loop(&condition, &body, 3)?]), &spec)?;
    let mapped = p.vmap(4, &[Some(0)], &[Some(0)])?;
    let (ys, map) = mapped
        .linearize()?
        .run(&[Tensor::from_slice(&[1., 2., 4., 8.], 4, &CPU)?])?;
    assert_eq!(ys[0].to_vec::<f64>()?, [8.; 4]);
    let seed = Tensor::ones(4, DType::F64, &CPU)?;
    assert_eq!(
        map.transpose()?.apply(&[seed])?[0].to_vec::<f64>()?,
        [8., 4., 2., 1.]
    );
    assert!(p.run(&[t(0.)?]).is_err());
    let key = RandomKey::new(143);
    let draw = make_ir(|x| Ok(vec![x[0].random_uniform(key)?]), &spec)?;
    let branch = make_ir(|x| Ok(vec![x[0].cond(&draw, &body, x)?]), &spec)?;
    let batched =
        branch.vmap_with_randomness(2, &[Some(0)], &[Some(0)], VmapRandomness::Different)?;
    let effects = batched.effects();
    assert_eq!(effects.len(), 1);
    assert_eq!(effects[0].key, Some(key));
    assert_eq!(effects[0].batch_rank, 1);
    assert_eq!(effects[0].path.len(), 3);
    Ok(())
}

#[test]
fn limits_are_attributes_and_while_records_only_executed_steps() -> Result<()> {
    let spec = [TensorSpec::of(&t(2.)?)];
    let cond = make_ir(|x| Ok(vec![x[0].lt_scalar(10.)?]), &spec)?;
    let body = make_ir(|x| Ok(vec![x[0].square()?]), &spec)?;
    for limit in [Some(2), Some(1_000_000), None] {
        let p = make_ir(|x| Ok(vec![x[0].while_loop(&cond, &body, limit)?]), &spec)?;
        assert_eq!(p.instructions().len(), 1);
        assert_eq!(p.pliron_ir(false)?.matches("rivet.while").count(), 1);
        let grad = p.grad()?;
        assert_eq!(grad.instructions().len(), 3);
        let x = [t(2.)?];
        assert_eq!(grad.freeze(true)?.run(&x)?[0].to_scalar::<f64>()?, 32.);
        assert_eq!(p.jvp()?.run(&[t(2.)?, t(3.)?])?[1].to_scalar::<f64>()?, 96.);
        #[cfg(target_os = "linux")]
        if limit == Some(2) {
            let kernel = p.compile()?;
            assert_eq!(kernel.run(&x)?[0].to_scalar::<f64>()?, 16.);
            assert!(kernel.run(&[t(1.)?]).is_err());
            assert_eq!(grad.compile()?.run(&x)?[0].to_scalar::<f64>()?, 32.);
        }
    }
    Ok(())
}

#[test]
fn symbolic_static_index_and_closed_captures() -> Result<()> {
    let x = t(2.)?;
    let p = make_ir(
        |xs| Ok(vec![xs[0].fori_loop(-1, 4, |i, c| c.add(&i.mul(&xs[0])?))?]),
        &[TensorSpec::of(&x)],
    )?;
    assert_eq!(p.pliron_ir(false)?.matches("rivet.for").count(), 1);
    assert_eq!(p.grad()?.run(&[x.clone()])?[0].to_scalar::<f64>()?, 6.);
    #[cfg(target_os = "linux")]
    assert_eq!(p.compile()?.run(&[x])?[0].to_scalar::<f64>()?, 12.);
    Ok(())
}
