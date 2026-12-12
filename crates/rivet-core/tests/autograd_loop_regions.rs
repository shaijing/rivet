#![cfg(feature = "autograd")]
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
